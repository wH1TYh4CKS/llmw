"""llmw CLI — single entry point for the workflow.

Convention: subcommands talk to the admin daemon when it is reachable; if not,
they fall back to running the same operation in-process. The CLI is therefore
useful even with no daemon running.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import requests
from huggingface_hub.utils import HfHubHTTPError

from llmw import (
    autoconfig,
    catalog,
    chat,
    downloader,
    hardware,
    hub_search,
    preempt,
    service,
    tokens,
)
from llmw.backends import backend_for_engine, get_active_backend, select_engine
from llmw.backends.base import ServerStateUnknown, SubprocessBackend
from llmw.client import AdminClient
from llmw.config import (
    ADMIN_PORT,
    ADVERTISED_HOST,
    BIND_HOST,
    LOG_DIR,
    PID_FILE,
    RUN_DIR,
    SERVE_PORT,
    ensure_dirs,
)
from llmw.config import GPU_LABELS as config_gpu_labels


def _print_json(obj: Any) -> None:
    print(json.dumps(obj, indent=2, default=str, sort_keys=True))


def _client() -> AdminClient | None:
    c = AdminClient()
    return c if c.is_up() else None


def _unpullable(repo: str) -> bool:
    """True, after one line on stderr, when `repo` cannot be a Hub repo name."""
    try:
        catalog.local_path_for(repo)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return True
    return False


def _odd_name(repo: str, keep_bad: bool = False) -> bool:
    """True, after one line on stderr, when `repo` cannot be a model folder and is not in the catalog."""
    try:
        catalog.local_path_for(repo)
    except ValueError as exc:
        if catalog.get(repo, keep_bad=keep_bad) is None:
            print(exc, file=sys.stderr)
            return True
    return False


# ---------- doctor ----------
def cmd_doctor(args: argparse.Namespace) -> int:
    ok = True

    def report(name: str, passed: bool, detail: str = "") -> None:
        nonlocal ok
        mark = "OK  " if passed else "FAIL"
        suffix = f" — {detail}" if detail else ""
        print(f"[{mark}] {name}{suffix}")
        if not passed:
            ok = False

    ensure_dirs()
    report("data dirs writable", os.access(RUN_DIR, os.W_OK), str(RUN_DIR))

    try:
        hw = hardware.detect()
        report(
            "GPU detect",
            hw.gpu_count > 0,
            f"{hw.gpu_count}x {hw.gpus[0].name if hw.gpus else 'unknown'}, "
            f"NVLink={hw.has_nvlink}, CC={hw.gpus[0].compute_capability if hw.gpus else '?'}",
        )
    except Exception as exc:
        report("GPU detect", False, str(exc))

    try:
        from llmw.env import build_subprocess_env
        env = build_subprocess_env()
        r = subprocess.run(
            [sys.executable, "-c", "import vllm; print(vllm.__version__)"],
            env=env, capture_output=True, text=True, timeout=30,
        )
        report("vllm import", r.returncode == 0, r.stdout.strip() or r.stderr.strip().splitlines()[-1] if r.stderr else "")
    except Exception as exc:
        report("vllm import", False, str(exc))

    token = tokens.get_api_token(create_if_missing=True)
    report("api token", bool(token), f"len={len(token)}")
    report("hf token", tokens.get_hf_token() is not None, "set" if tokens.get_hf_token() else "MISSING — `llmw token set-hf <value>` if pulling gated models")

    try:
        svc = service.status()
        state = svc.get("active") or "unknown"
        detail = f"{state}, enabled={svc.get('enabled')}, linger={svc.get('linger')}"
        if not svc.get("unit_exists"):
            detail = "not installed — `llmw service install`"
        report("systemd service", state == "active", detail)
    except Exception as exc:
        report("systemd service", False, str(exc))

    client = _client()
    daemon_state = f"http://127.0.0.1:{ADMIN_PORT}" if client else "not reachable (try `llmw service install` then `llmw service status`)"
    print(f"[INFO] admin daemon — {daemon_state}")

    print()
    print(f"Advertised LAN URL:  http://{ADVERTISED_HOST}:{SERVE_PORT}/v1")
    print(f"API key:             {tokens.MASK + ' (set)' if token else 'not set'}")
    return 0 if ok else 1


# ---------- monitor ----------
def _fmt_bar(pct: float, width: int = 20) -> str:
    pct = max(0, min(100, pct))
    fill = int(width * pct / 100)
    return "█" * fill + "░" * (width - fill)


def _color(value: float, warn: float, crit: float) -> str:
    if value >= crit:
        return "\033[31m"
    if value >= warn:
        return "\033[33m"
    return "\033[32m"


RESET = "\033[0m"

# Physical-card labels moved to config so the TUI reads the same map without
# importing the CLI (and so `LLMW_GPU_LABELS` can override them on another rig).
GPU_LABELS = config_gpu_labels


def cmd_monitor(args: argparse.Namespace) -> int:
    import time
    use_color = not args.no_color and sys.stdout.isatty()
    prev: dict[str, Any] | None = None
    if args.once:
        m = _fetch_vllm_metrics()
        _render_monitor(_fetch_snapshot(), use_color, status=_fetch_status(), metrics=m, prev_metrics=None)
        return 0
    try:
        while True:
            snap = _fetch_snapshot()
            status = _fetch_status()
            m = _fetch_vllm_metrics()
            if not args.no_clear and sys.stdout.isatty():
                sys.stdout.write("\033[2J\033[H")
            _render_monitor(snap, use_color, status=status, metrics=m, prev_metrics=prev)
            sys.stdout.flush()
            prev = m
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print()
        return 0


def _fetch_vllm_metrics() -> dict[str, Any] | None:
    client = _client()
    try:
        if client:
            return client.vllm_metrics()
        from llmw.backends import get_active_backend
        backend = get_active_backend()
        return backend.metrics() if backend else None
    except Exception:
        return None


def _fetch_snapshot() -> dict[str, Any]:
    client = _client()
    if client:
        return client.gpu()
    return hardware.snapshot()


def _fetch_status() -> dict[str, Any] | None:
    client = _client()
    if client:
        try:
            return client.status()
        except Exception:
            return None
    return None


def _render_monitor(
    snap: dict[str, Any], use_color: bool,
    status: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
    prev_metrics: dict[str, Any] | None = None,
) -> None:
    import time
    ts = time.strftime("%H:%M:%S", time.localtime(snap.get("ts", time.time())))
    print(f"=== llmw monitor  [{ts}]   (Ctrl-C to exit) ===")
    if status and status.get("running"):
        repo = status.get("repo", "?")
        up = int(status.get("uptime_s") or 0)
        healthy = "✓" if status.get("healthy") else "?"
        print(f"Serving: {repo}  pid={status.get('pid')}  up={up//60}m{up%60}s  healthy={healthy}")
    elif status:
        print("Serving: not running")
    print()
    if snap.get("error"):
        print(f"No NVIDIA card can be read: {snap['error']}")
    elif not snap.get("gpus"):
        print("No NVIDIA card was found")
    else:
        print(f"{'GPU':<4} {'name':<22} {'util':<28} {'VRAM':<22} {'temp':<10} {'power':<14} {'clocks SM/MEM':<14}")
    for g in snap.get("gpus", []):
        util = g.get("gpu_util_pct") or 0
        vram_used = g.get("vram_used_gb") or 0
        vram_tot = g.get("vram_total_gb") or 1
        vram_pct = (vram_used / vram_tot) * 100
        temp = g.get("temp_c") or 0
        power = g.get("power_w")
        power_lim = g.get("power_limit_w")
        sm_mhz = g.get("sm_mhz") or 0
        mem_mhz = g.get("mem_mhz") or 0

        util_color = _color(util, 70, 95) if use_color else ""
        temp_color = _color(temp, 75, 85) if use_color else ""
        vram_color = _color(vram_pct, 85, 95) if use_color else ""
        rst = RESET if use_color else ""

        util_bar = f"{util_color}{_fmt_bar(util)} {util:>3}%{rst}"
        vram_bar = f"{vram_color}{vram_used:>5.1f}/{vram_tot:.0f}GB{rst}"
        temp_s = f"{temp_color}{temp}°C{rst}"
        power_s = f"{power:>5.0f}/{power_lim:.0f}W" if power is not None and power_lim is not None else "-"
        clocks_s = f"{sm_mhz}/{mem_mhz}"
        name = GPU_LABELS.get(g["index"]) or (g.get("name") or "?").replace("NVIDIA GeForce ", "")[:21]
        print(f"#{g['index']:<3} {name:<22} {util_bar:<35} {vram_bar:<28} {temp_s:<16} {power_s:<14} {clocks_s:<14}")
    if metrics and metrics.get("available"):
        print()
        running = metrics.get("running", 0)
        waiting = metrics.get("waiting", 0)
        kv = metrics.get("kv_cache_pct") or 0
        req_tot = metrics.get("requests_total", 0)
        prompt_tot = metrics.get("prompt_tokens_total", 0)
        gen_tot = metrics.get("generation_tokens_total", 0)
        cached = metrics.get("prompt_tokens_cached", 0)
        cache_hit_rate = (cached / prompt_tot * 100) if prompt_tot else 0
        ttft = metrics.get("ttft_avg_s")
        tpot = metrics.get("tpot_avg_s")
        e2e = metrics.get("e2e_latency_avg_s")

        prompt_tps = gen_tps = 0.0
        if prev_metrics and prev_metrics.get("available"):
            dt = (metrics.get("ts", 0) - prev_metrics.get("ts", 0)) or 1
            prompt_tps = max(0.0, (prompt_tot - prev_metrics.get("prompt_tokens_total", 0)) / dt)
            gen_tps = max(0.0, (gen_tot - prev_metrics.get("generation_tokens_total", 0)) / dt)

        run_color = _color(running, 1, 4) if use_color else ""
        kv_color = _color(kv, 70, 90) if use_color else ""
        rst = RESET if use_color else ""
        bar_kv = _fmt_bar(kv, 20)

        print("=== server metrics ===")
        print(f"queue:        {run_color}running={running}{rst}  waiting={waiting}  total_served={req_tot}")
        print(f"KV cache:     {kv_color}{bar_kv} {kv:>4.1f}%{rst}")
        print(f"throughput:   prompt={prompt_tps:>7.1f} tok/s   gen={gen_tps:>7.1f} tok/s   (rate since last refresh)")
        print(f"totals:       prompt={prompt_tot}  gen={gen_tot}  cached={cached} ({cache_hit_rate:.1f}% hit)")
        if ttft is not None:
            ttft_ms = ttft * 1000
            tpot_ms = (tpot or 0) * 1000
            e2e_s = e2e or 0
            print(f"latency avg:  TTFT={ttft_ms:>6.0f} ms   TPOT={tpot_ms:>5.1f} ms ({(1/tpot if tpot else 0):>5.1f} tok/s/req)   e2e={e2e_s:>5.2f}s")
    elif metrics is not None and not metrics.get("available"):
        print()
        print(f"vLLM metrics: unavailable ({metrics.get('error', 'no server')})")

    procs = []
    for g in snap.get("gpus", []):
        for p in g.get("procs", []):
            procs.append((g["index"], p["pid"], p["vram_mb"]))
    if procs:
        print()
        print("processes:")
        for gi, pid, mb in procs:
            print(f"  GPU#{gi}  pid={pid:<8} vram={mb:.0f} MB")


# ---------- hardware ----------
def cmd_hw(args: argparse.Namespace) -> int:
    client = _client()
    data = client.hw() if client else hardware.require().to_dict()
    _print_json(data)
    if data.get("gpus") == []:
        print(hardware.NO_CARD, file=sys.stderr)
    return 0


# ---------- token ----------
def cmd_token(args: argparse.Namespace) -> int:
    if args.action == "show":
        print(tokens.get_api_token())
    elif args.action == "rotate":
        new = tokens.rotate_api_token()
        print(new)
    elif args.action == "set-hf":
        tokens.set_hf_token(args.value)
        print("HF token saved")
    return 0


# ---------- catalog / pull / list / remove ----------
def cmd_pull(args: argparse.Namespace) -> int:
    if _unpullable(args.repo):
        return 2
    client = _client()
    if client:
        result = client.pull(args.repo, args.revision)
        _print_json(result)
        return 0
    entry = downloader.ensure_downloaded(args.repo, args.revision, progress=lambda m: print(m))
    _print_json(entry.to_dict())
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    client = _client()
    if client:
        data = client.list_catalog()
        try:
            active_repo = (client.status() or {}).get("repo")
        except Exception:
            active_repo = None
    else:
        data = {"models": [e.to_dict() for e in catalog.refresh_all()]}
        backend = get_active_backend()
        active_repo = backend.status().get("repo") if backend else None

    models = data.get("models", [])
    if not models:
        print("(no models in catalog — try `llmw pull <repo>`)")
        return 0
    if args.json:
        for m in models:
            m["downloaded"] = catalog.is_downloaded(m["repo"])
            m["active"] = (m["repo"] == active_repo)
        _print_json(data)
        return 0

    try:
        total_vram = sum(g.vram_total_gb for g in hardware.detect().gpus)
    except Exception:
        total_vram = None

    # Sort: active first, then downloaded, then by repo name.
    def _sort_key(m: dict) -> tuple:
        is_active = m["repo"] == active_repo
        is_dl = catalog.is_downloaded(m["repo"])
        return (0 if is_active else 1, 0 if is_dl else 1, m["repo"].lower())
    models = sorted(models, key=_sort_key)

    print(f"{'':2} {'repo':<58} {'size':>9} {'quant':<10} {'moe':<4} {'state':<13} {'fits':<5} {'last used'}")
    for m in models:
        is_active = (m["repo"] == active_repo)
        is_dl = catalog.is_downloaded(m["repo"])
        marker = "▶ " if is_active else ("· " if is_dl else "  ")
        size_gb = m.get("size_gb")
        size = f"{size_gb:.1f}GB" if isinstance(size_gb, (int, float)) else "?"
        quant = m.get("quantization") or "fp16"
        moe = "yes" if m.get("is_moe") else ""
        state = "ACTIVE" if is_active else ("downloaded" if is_dl else "metadata")
        fits = ""
        if total_vram and isinstance(size_gb, (int, float)):
            fits = "yes" if size_gb < total_vram * 0.92 else "no"
        last = (m.get("last_used_at") or "")[:10]
        print(f"{marker}{m['repo']:<58} {size:>9} {quant:<10} {moe:<4} {state:<13} {fits:<5} {last}")

    dl = sum(1 for m in models if catalog.is_downloaded(m["repo"]))
    print(f"\n{dl}/{len(models)} downloaded · {'1 active' if active_repo else 'none active'} · run `llmw use <repo>` to switch")
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    hw_error = None
    client = _client()
    if client:
        payload = client.search(
            args.query, limit=args.limit, sort=args.sort,
            quant=args.quant, include_gguf=args.include_gguf,
            fit=args.fit, no_enrich=args.no_enrich,
            include_incompatible=args.include_incompatible,
        )
        results = payload.get("results", [])
        meta = payload.get("compat_meta") or {}
        hw_error = payload.get("hw_error")
    else:
        hw = None
        if not args.no_enrich:
            try:
                hw = hardware.require().to_dict()
            except hardware.NoCard as exc:
                if args.fit:  # nothing to filter on
                    raise
                hw_error = str(exc)
        results, meta = hub_search.search(
            args.query, limit=args.limit, sort=args.sort,
            quant=args.quant, include_gguf=args.include_gguf,
            enrich=not args.no_enrich, fit_only=args.fit, hw=hw,
            include_incompatible=args.include_incompatible,
        )
    if hw_error:
        print(hw_error, file=sys.stderr)
    if args.json:
        _print_json({"results": results, "compat_meta": meta})
        return 0
    drops = meta.get("filtered_incompatible") or {}
    if drops and not args.include_incompatible:
        total = sum(drops.values())
        print(f"# filtered {total} incompatible result(s):")
        for reason, n in sorted(drops.items(), key=lambda x: -x[1]):
            print(f"#   - {n}x {reason}")
        print("# use --include-incompatible to see them")
    if not results:
        print("(no matches — try a broader query, drop `--fit`, or `--include-incompatible`)")
        return 0
    print(f"{'repo':<58} {'dl':>9} {'size':>8} {'quant':<10} {'moe':<4} {'' if hw_error else 'fit  '}{'gated':<5}")
    for m in results:
        size = f"{m['size_gb']:.1f}GB" if m.get("size_gb") else "?"
        fits = "yes" if m.get("fits") is True else "no" if m.get("fits") is False else "?"
        moe = "yes" if m.get("moe") else "no"
        fit_cell = "" if hw_error else f"{fits:<4} "
        print(
            f"{m['repo']:<58} {m['downloads']:>9} {size:>8} "
            f"{m['quant']:<10} {moe:<4} {fit_cell}{'yes' if m['gated'] else 'no':<5}"
        )
    return 0


def cmd_remove(args: argparse.Namespace) -> int:
    if _odd_name(args.repo):
        return 2
    client = _client()
    if client:
        _print_json(client.remove(args.repo))
        return 0
    removed = catalog.remove(args.repo)
    print("removed" if removed else "not in catalog")
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    entry = catalog.get(args.repo)
    if entry is None:
        print(f"unknown repo: {args.repo}")
        return 1
    _print_json(entry.to_dict())
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    if _odd_name(args.repo):
        return 2
    overrides: dict[str, Any] = {}
    if args.engine:
        overrides["engine"] = args.engine
    if getattr(args, "llama_runtime", None):
        overrides["runtime"] = args.llama_runtime
    if getattr(args, "quant", None):
        overrides["quant"] = args.quant
    client = _client()
    if client:
        _print_json(client.plan(args.repo, overrides=overrides))
        return 0
    entry = catalog.refresh_entry(args.repo) or catalog.get(args.repo)
    if entry is None:
        print(f"unknown repo: {args.repo} — pull it first with `llmw pull`")
        return 1
    hw = hardware.require()
    engine = select_engine(entry, args.engine)
    overrides.setdefault("api_key", tokens.get_api_token())
    if engine == "llama-cpp":
        from llmw.catalog import resolve_gguf
        gguf_path = resolve_gguf(entry.local_path or args.repo, overrides.get("quant"))
        launch = autoconfig.plan_llama_cpp(hw, entry, gguf_path, overrides=overrides)
    else:
        launch = autoconfig.plan(hw, entry, overrides=overrides)
    _print_json({"engine": engine, **launch.to_dict()})
    return 0


def cmd_ask_claude(args: argparse.Namespace) -> int:
    entry = catalog.get(args.repo)
    if entry is None:
        print(f"unknown repo: {args.repo}")
        return 1
    hw = hardware.require()
    print(autoconfig.ask_claude_prompt(hw, entry))
    return 0


# ---------- serve / stop / status / logs ----------
def cmd_use(args: argparse.Namespace) -> int:
    if _odd_name(args.repo, keep_bad=args.dry_run):
        return 2
    overrides: dict[str, Any] = {}
    if args.max_model_len:
        overrides["max_model_len"] = args.max_model_len
    if args.tp:
        overrides["tensor_parallel_size"] = args.tp
    if args.pp:
        overrides["pipeline_parallel_size"] = args.pp
    if args.max_num_seqs is not None:
        overrides["max_num_seqs"] = args.max_num_seqs
    if args.custom_all_reduce:
        overrides["custom_all_reduce"] = True
    if args.preset:
        overrides["preset"] = args.preset
    if args.no_tool_calls:
        overrides["disable_tool_calls"] = True
    if args.reasoning_parser:
        overrides["reasoning_parser"] = args.reasoning_parser
    if args.no_reasoning_parser:
        overrides["disable_reasoning_parser"] = True
    if args.reasoning_budget is not None:
        overrides["reasoning_budget"] = args.reasoning_budget
    if args.kv_cache_dtype:
        overrides["kv_cache_dtype"] = args.kv_cache_dtype
    if args.engine:
        overrides["engine"] = args.engine
    if args.llama_runtime:
        overrides["runtime"] = args.llama_runtime
    if args.ctx:
        overrides["ctx"] = args.ctx
    if args.quant:
        overrides["quant"] = args.quant
    client = _client()
    if client and args.preempt:  # the daemon may be on another machine: never preempt from here
        print(f"--preempt does nothing with the daemon; on the server run `llmw down`, "
              f"then `llmw use {args.repo} --preempt`", file=sys.stderr)
    if client and args.dry_run:
        try:  # asking the daemon needs the key, and a dry run creates none
            tokens.get_api_token(create_if_missing=False)
        except FileNotFoundError:
            print("no API key yet, so the daemon was not asked; a dry run creates none "
                  "(`llmw token show` creates it)", file=sys.stderr)
            return 1
        if client.hw().get("gpus") == []:  # /plan answers for zero cards too
            raise hardware.NoCard(hardware.NO_CARD)
        _print_json(client.plan(args.repo, overrides=overrides))
        return 0
    if client:
        result = client.serve(args.repo, overrides=overrides, wait=not args.no_wait, timeout_s=args.timeout)
        _print_json(result)
        return 0 if result.get("healthy") is not False else 1
    hardware.require(need_card=True)  # before any download or preempt
    entry = catalog.get(args.repo, keep_bad=args.dry_run)
    locally_ready = entry is not None and _locally_ready(entry)
    if entry is None or (not locally_ready and not catalog.is_downloaded(args.repo)):
        if _unpullable(args.repo):
            return 2
        if args.dry_run:
            size = f"about {entry.size_gb} GB" if entry and entry.size_gb else "size unknown"
            print(f"{args.repo} is not downloaded (download: {size}); nothing was downloaded, "
                  f"run `llmw pull {args.repo}` first", file=sys.stderr)
            return 1
        entry = downloader.ensure_downloaded(args.repo, "main", progress=lambda m: print(m))
    entry = catalog.refresh_entry(args.repo, save=not args.dry_run) or entry
    if args.preempt and args.dry_run:
        print("[preempt] dry run, nothing is stopped or ended; the plan uses the VRAM free now:", file=sys.stderr)
        for line in preempt.preview():
            print(f"[preempt] {line}", file=sys.stderr)
    desktop = _Desktop(due=args.preempt and not args.dry_run)
    if desktop.due:  # held until the server is started: no other terminal gives the desktop back
        try:
            desktop.lock = preempt.lock()
        except OSError as exc:
            print("nothing was stopped or started: " + preempt.lock_problem(exc), file=sys.stderr)
            return 1
        if desktop.lock is None:
            print("a llmw use --preempt or stop --restore is running; nothing was stopped or started",
                  file=sys.stderr)
            return 1
        blocker = SubprocessBackend.start_blocker()  # before the desktop or a program is touched
        if blocker:
            desktop.unlock()
            print(f"{blocker} (nothing was stopped)", file=sys.stderr)
            return 1
    with _signals_interrupt(desktop):
        try:
            if desktop.due:
                rec = preempt.preempt(verbose=True)
                if rec.note:
                    print(f"# preempt warning: {rec.note}")
            return _plan_and_start(args, entry, overrides, desktop)
        except BaseException:  # Ctrl-C, SIGTERM, SIGHUP too
            desktop.back()  # before the error is shown
            raise
        finally:
            desktop.unlock()


@contextmanager
def _signals_interrupt(desktop: _Desktop) -> Iterator[None]:
    """While the desktop is owed, SIGTERM and SIGHUP end the command like Ctrl-C does."""
    old: dict[int, Any] = {}
    raised = False

    def interrupt(signum: int, frame: Any) -> None:
        nonlocal raised
        if desktop.due and not raised:  # a second signal must not cut the give-back short
            raised = True
            raise SystemExit(128 + signum)

    if desktop.due:
        for name in ("SIGTERM", "SIGHUP"):
            sig = getattr(signal, name, None)  # Windows has no SIGHUP
            if sig is not None and signal.getsignal(sig) != signal.SIG_IGN:  # nohup stays
                old[sig] = signal.signal(sig, interrupt)
    try:
        yield
    finally:
        for sig, handler in old.items():
            signal.signal(sig, handler)


class _Desktop:
    """What a failed `use --preempt` still owes: the desktop, given back once."""

    def __init__(self, due: bool) -> None:
        self.due = due
        self.server: Any = None  # the backend that starts, or started, this command's server
        self.started = False  # its start() has returned
        self.before: int | None = None  # the server active.json named before start()
        self.lock: Any = None  # preempt.lock(), until the server is started

    def unlock(self) -> None:
        if self.lock:
            self.lock.close()
            self.lock = None

    def back(self) -> None:
        if not self.due:
            return
        self.due = False
        try:
            if self.server:  # an event may fall between start() returning and `started`
                state = None if self.started else self.server._read_active()
                if self.started or (state and state.pid != self.before):
                    self.server.stop()  # a desktop must not start while our server holds the cards
        finally:
            preempt.restore(verbose=True, held=self.lock)


def _plan_and_start(args: argparse.Namespace, entry: Any, overrides: dict[str, Any], desktop: _Desktop) -> int:
    hw = hardware.require(need_card=True)  # again: free VRAM after preempt
    engine = select_engine(entry, args.engine)
    # a dry run shows the key masked, so it must not create one
    overrides.setdefault("api_key", tokens.MASK if args.dry_run else tokens.get_api_token())
    if engine == "llama-cpp":
        from llmw.catalog import resolve_gguf
        gguf_path = resolve_gguf(entry.local_path or args.repo, overrides.get("quant"))
        launch = autoconfig.plan_llama_cpp(hw, entry, gguf_path, overrides=overrides)
    else:
        launch = autoconfig.plan(hw, entry, overrides=overrides)
    if args.dry_run:
        _print_json({"engine": engine, **launch.to_dict()})
        return 0
    print(f"# {engine} launch args:")
    for a in tokens.mask_args(launch.args):
        print(f"  {a}")
    if launch.env:
        print("# subprocess env:")
        for k, v in tokens.mask_env(launch.env).items():
            print(f"  {k}={v}")
    if launch.warnings:
        print("# warnings:")
        for w in launch.warnings:
            print(f"  ! {w}")
    backend = backend_for_engine(engine, runtime=overrides.get("runtime") or (entry.runtime or "python"))
    existing = backend._read_active()
    desktop.before = existing.pid if existing else None
    desktop.server = backend
    state = backend.start(entry.repo, launch.args, port=SERVE_PORT, env_extra=launch.env, binary=launch.binary)
    desktop.started = True
    desktop.unlock()
    catalog.touch_last_used(entry.repo, launch.args)
    print(f"started {engine} pid={state.pid} port={state.port} engine={state.engine} log={state.log_path}")
    if not args.no_wait:
        ok = backend.wait_healthy(state.port, args.timeout)
        if not ok:
            desktop.back()
        print("healthy" if ok else "DID NOT become healthy in time — check logs")
        return 0 if ok else 1
    return 0


def _locally_ready(entry: Any) -> bool:
    """True when entry.local_path points at a dir containing model files —
    covers custom local snapshots outside MODELS_DIR (e.g. ~/R2_TQ3_4S)."""
    path = entry.local_path
    if not path:
        return False
    p = Path(path)
    if not p.is_dir():
        return False
    return any(p.glob("*.gguf")) or any(p.glob("*.safetensors")) or (p / "config.json").is_file()


def cmd_stop(args: argparse.Namespace) -> int:
    client = _client()
    if client:
        answer = client.stop()
        left = answer.pop("not_cleared", None)
        _print_json(answer)
    else:
        backend = get_active_backend()
        stopped = backend.stop() if backend else False
        # With --restore an unreadable file stays: the desktop never starts in the command that
        # removes it. restore() below names it and `llmw stop`.
        keep = getattr(args, "restore", False) and SubprocessBackend.server_state()[1]
        left = None if keep else SubprocessBackend.clear_dead_state()
        if stopped:
            print("stopped")
        elif not left:
            print("nothing running")
    if left:
        print(left, file=sys.stderr)
    if getattr(args, "restore", False):
        result = preempt.restore(verbose=True)
        _print_json(result)
        if result.get("holding") or result.get("damaged") or result.get("busy"):
            return 1
    return 1 if left else 0


def cmd_status(args: argparse.Namespace) -> int:
    client = _client()
    if client:
        _print_json(client.status())
        return 0
    backend = get_active_backend()
    _print_json(backend.status() if backend else {"running": False, "engine": None})
    return 0


def cmd_logs(args: argparse.Namespace) -> int:
    backend = get_active_backend()
    if backend is None:
        print("no active server — nothing running")
        return 1
    state = backend._read_active()
    log = Path(state.log_path) if state else None
    if log is None or not log.exists():
        candidates = sorted(LOG_DIR.glob("vllm-*.log"))
        log = candidates[-1] if candidates else None
    if log is None:
        print("no logs found")
        return 1
    if args.follow:
        try:
            for part in tokens.follow_masked(log):
                print(part, end="", flush=True)
        except KeyboardInterrupt:
            pass
        return 0
    print(tokens.mask_text(log.read_text("utf-8", errors="replace"))[-50_000:])
    return 0


# ---------- daemon control ----------
def cmd_daemon(args: argparse.Namespace) -> int:
    if args.detach:
        return _daemon_detach()
    from llmw import daemon as daemon_mod
    daemon_mod.run(host=BIND_HOST, port=ADMIN_PORT)
    return 0


def _daemon_detach() -> int:
    ensure_dirs()
    if PID_FILE.exists():
        try:
            pid = int(PID_FILE.read_text().strip())
            os.kill(pid, 0)
            print(f"admin daemon already running pid={pid}")
            return 0
        except (ValueError, ProcessLookupError):
            PID_FILE.unlink(missing_ok=True)
    log = LOG_DIR / f"daemon-{int(time.time())}.log"
    cmd = [sys.executable, "-m", "llmw.daemon"]
    with tokens.open_private(log) as f:
        proc = subprocess.Popen(
            cmd, stdout=f, stderr=subprocess.STDOUT,
            start_new_session=True, cwd=str(RUN_DIR),
        )
    PID_FILE.write_text(str(proc.pid), encoding="utf-8")
    time.sleep(1.5)
    c = AdminClient()
    if c.is_up():
        print(f"admin daemon started pid={proc.pid} port={ADMIN_PORT} log={log}")
        return 0
    print(f"daemon failed to come up — check {log}")
    return 1


def cmd_chat(args: argparse.Namespace) -> int:
    prompt = " ".join(args.prompt or []).strip()
    common = dict(
        system=args.system, max_tokens=args.max_tokens, temperature=args.temperature,
        show_thinking=args.show_thinking,
    )
    if prompt:
        return chat.run_oneshot(prompt, **common)
    return chat.run_repl(**common)


def cmd_agent(args: argparse.Namespace) -> int:
    """Tool-calling loop over the active model. `--pinball` renders the same run
    on the TUI board instead of as transcript lines."""
    from llmw.agent import console
    from llmw.agent.loop import LoopConfig

    prompt = " ".join(args.prompt or []).strip()
    cfg = LoopConfig(
        max_steps=args.max_steps, max_tokens=args.max_tokens,
        temperature=args.temperature, think=args.think,
    )
    if args.pinball:
        if not prompt:
            print("--pinball needs a prompt", file=sys.stderr)
            return 2
        if args.allow_bash:
            print("--allow-bash cannot be combined with --pinball (no place to ask y/n)",
                  file=sys.stderr)
            return 2
        # Checked before the UI takes the terminal: an offline agent should be
        # one sentence in the shell, not a board that animates a failure.
        if console.preflight(cfg) is None:
            return console.OFFLINE
        try:
            from llmw.tui.pinball_app import run_pinball
        except ImportError as exc:
            print(f"the pinball screen needs the TUI extra: pip install 'llmw[tui]'  ({exc})",
                  file=sys.stderr)
            return 1
        return run_pinball(prompt, root=args.root, cfg=cfg)
    if prompt:
        return console.run_oneshot(prompt, root=args.root, cfg=cfg, allow_bash=args.allow_bash)
    return console.run_repl(root=args.root, cfg=cfg, allow_bash=args.allow_bash)


def cmd_env(args: argparse.Namespace) -> int:
    base = f"http://{ADVERTISED_HOST}:{SERVE_PORT}/v1"
    tok = tokens.get_api_token()
    if args.bash:
        print(f"export OPENAI_BASE_URL={base}")
        print(f"export OPENAI_API_KEY={tok}")
    elif args.fish:
        print(f"set -gx OPENAI_BASE_URL {base}")
        print(f"set -gx OPENAI_API_KEY  {tok}")
    else:
        print(f'export OPENAI_BASE_URL="{base}"')
        print(f'export OPENAI_API_KEY="{tok}"')
        print()
        print("# Paste those lines into your shell. For zsh/bash, also works with `eval $(llmw env)`.")
    return 0


def cmd_refresh(args: argparse.Namespace) -> int:
    if args.repo:
        entry = catalog.refresh_entry(args.repo)
        if entry is None:
            print(f"unknown repo: {args.repo}")
            return 1
        _print_json(entry.to_dict())
        return 0
    entries = catalog.refresh_all()
    print(f"refreshed {len(entries)} catalog entries")
    for e in entries:
        print(f"  {e.repo:<60} {e.size_gb or 0:>6.1f} GB  ctx={e.context_length} quant={e.quantization}")
    return 0


def cmd_service(args: argparse.Namespace) -> int:
    action = args.action
    if action == "install":
        result = service.install()
        _print_json(result)
        if result.get("linger_hint"):
            print(f"\nNOTE: {result['linger_hint']}", file=sys.stderr)
        return 0 if result.get("is_active") == "active" else 1
    if action == "uninstall":
        _print_json(service.uninstall())
        return 0
    if action == "status":
        _print_json(service.status())
        return 0
    if action == "logs":
        cmd = ["journalctl", "--user", "-u", service.SERVICE_NAME, "-n", "200"]
        if args.follow:
            cmd.append("-f")
        try:
            with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, errors="replace") as proc:
                for line in proc.stdout:
                    print(tokens.mask_text(line), end="", flush=True)
        except KeyboardInterrupt:
            pass
        return 0
    print(f"unknown service action: {action}", file=sys.stderr)
    return 2


def _live_daemon_pid() -> int | None:
    """Pid from PID_FILE if that process is alive; clears the file if it is not."""
    if not PID_FILE.exists():
        return None
    try:
        pid = int(PID_FILE.read_text().strip())
        os.kill(pid, 0)
        return pid
    except (ValueError, OSError):
        PID_FILE.unlink(missing_ok=True)
        return None


def _terminate(pid: int, grace_s: float = 10.0) -> bool:
    """SIGTERM a pid and wait out the grace period. True once it is gone."""
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return True
    deadline = time.time() + grace_s
    while time.time() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.5)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


def shutdown_daemon() -> dict[str, Any]:
    """Stop the admin daemon. Shared by `llmw down` and the TUI's QUIT flow.

    Stops the daemon only — never vLLM. Callers that also want the model gone
    call `client.stop()` first, so a failed model stop can abort before the
    control plane disappears.

    Returns {"result", "message", "pid"} where result is one of:
      stopped        — we SIGTERMed our own daemon and it exited
      stop_failed    — it did not exit within the grace period
      unit_managed   — the admin port answers but no pidfile owns it: the
                       systemd unit runs `-m llmw.daemon` and never writes
                       PID_FILE, so we cannot address it this way
      not_running    — nothing on the pidfile, nothing on the port
    """
    pid = _live_daemon_pid()
    if pid is None:
        if AdminClient().is_up():
            return {
                "result": "unit_managed",
                "pid": None,
                "message": (
                    f"admin daemon answers on :{ADMIN_PORT} but no pidfile owns it — "
                    f"it is unit-managed. Stop it with `llmw service uninstall` or "
                    f"`systemctl --user stop {service.SERVICE_NAME}`."
                ),
            }
        return {"result": "not_running", "pid": None, "message": "no daemon"}

    if _terminate(pid):
        PID_FILE.unlink(missing_ok=True)
        return {"result": "stopped", "pid": pid, "message": f"admin daemon stopped pid={pid}"}
    return {
        "result": "stop_failed",
        "pid": pid,
        "message": f"admin daemon pid={pid} did not exit within 10s — still running",
    }


def _tui_preflight(no_autostart: bool = False) -> tuple[int, str]:
    """Reachability, then autostart, then authorization. Returns (code, message).

    Reachability is checked by port, not by pidfile: the systemd unit never
    writes PID_FILE, so the pidfile path would spawn a second daemon that fails
    to bind :8001. Authorization is checked separately because `/health` takes
    no token — reachable is not the same as allowed in.
    """
    from llmw.tui import logs, probe
    from llmw.tui.workers import AUTH, DAEMON_DOWN, Workers

    # Before the first worker call: an un-set-up "llmw.tui" logger has no
    # handlers, so logging's lastResort dumps the line straight to stderr —
    # right where the clean preflight message is about to go.
    logs.setup()
    workers = Workers()
    if not workers.reachable():
        if no_autostart:
            return 1, f"admin daemon is not answering on :{ADMIN_PORT} (--no-autostart)"
        verdict = probe.autostart_verdict()
        if not verdict.allowed:
            return 1, verdict.reason
        if _daemon_detach() != 0:
            return 1, "could not start the admin daemon"

    result = workers.authorize()
    if result.ok:
        return 0, ""
    if result.code == AUTH:
        return 1, result.message
    if result.code == DAEMON_DOWN:
        return 1, f"daemon unreachable on :{ADMIN_PORT} — {result.message}"
    return 1, f"{result.code}: {result.message}"


def cmd_tui(args: argparse.Namespace) -> int:
    try:
        from llmw.tui.app import run_tui
    except ImportError as exc:
        print(f"llmw tui needs Textual: pip install 'llmw[tui]'  ({exc})", file=sys.stderr)
        return 1

    code, message = _tui_preflight(no_autostart=getattr(args, "no_autostart", False))
    if code != 0:
        print(message, file=sys.stderr)
        return code
    return run_tui()


def cmd_down(args: argparse.Namespace) -> int:
    client = _client()
    if client:
        try:
            client.stop()
        except Exception:
            pass
    outcome = shutdown_daemon()
    print(outcome["message"])
    return 1 if outcome["result"] == "stop_failed" else 0


# ---------- parser ----------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="llmw", description="Local LLM workflow for vLLM (Linux server + LAN clients)")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("doctor", help="run setup health checks").set_defaults(func=cmd_doctor)
    sub.add_parser("hw", help="show hardware profile").set_defaults(func=cmd_hw)

    sp = sub.add_parser("monitor", help="live GPU utilization / temp / power dashboard")
    sp.add_argument("--interval", type=float, default=2.0, help="refresh seconds (default 2)")
    sp.add_argument("--once", action="store_true", help="print one snapshot and exit")
    sp.add_argument("--no-clear", action="store_true", help="don't clear screen between refreshes")
    sp.add_argument("--no-color", action="store_true", help="disable ANSI colors")
    sp.set_defaults(func=cmd_monitor)

    sp = sub.add_parser("token", help="API/HF token management")
    sp.add_argument("action", choices=["show", "rotate", "set-hf"])
    sp.add_argument("value", nargs="?")
    sp.set_defaults(func=cmd_token)

    sp = sub.add_parser("pull", help="download a model from HF")
    sp.add_argument("repo")
    sp.add_argument("--revision", default="main")
    sp.set_defaults(func=cmd_pull)

    sp = sub.add_parser("list", help="list cataloged models")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_list)

    sp = sub.add_parser("search", help="search Hugging Face Hub for models")
    sp.add_argument("query")
    sp.add_argument("--limit", type=int, default=20)
    sp.add_argument("--sort", default="downloads", choices=["downloads", "likes", "trendingScore", "lastModified"])
    sp.add_argument("--quant", choices=["awq", "gptq", "fp8", "int4", "int8", "fp16"], help="filter by quantization")
    sp.add_argument("--include-gguf", action="store_true", help="include GGUF-only repos (not vLLM-compatible)")
    sp.add_argument("--fit", action="store_true", help="show only models whose weights fit on this hardware")
    sp.add_argument("--no-enrich", action="store_true", help="skip size lookups (faster, no MoE/fit info)")
    sp.add_argument("--include-incompatible", action="store_true", help="show formats your GPUs cannot run (NVFP4, MXFP4, etc.)")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_search)

    sp = sub.add_parser("remove", help="remove a model from the catalog (does not delete files)")
    sp.add_argument("repo")
    sp.set_defaults(func=cmd_remove)

    sp = sub.add_parser("info", help="show catalog entry for one repo")
    sp.add_argument("repo")
    sp.set_defaults(func=cmd_info)

    sp = sub.add_parser("plan", help="preview launch args without starting")
    sp.add_argument("repo")
    sp.add_argument("--engine", choices=["auto", "vllm", "llama-cpp"], help="serving engine (default auto)")
    sp.add_argument("--llama-runtime", choices=["python", "native"], dest="llama_runtime", help="llama.cpp runtime (native required for TQ3 quants)")
    sp.add_argument("--quant", help="llama.cpp: filter GGUF files by quant substring")
    sp.set_defaults(func=cmd_plan)

    sp = sub.add_parser("ask-claude", help="print a prompt to hand to Claude for unfamiliar models")
    sp.add_argument("repo")
    sp.set_defaults(func=cmd_ask_claude)

    sp = sub.add_parser("use", help="start serving the given model (vLLM or llama.cpp)")
    sp.add_argument("repo")
    sp.add_argument("--engine", choices=["auto", "vllm", "llama-cpp"], help="serving engine (default auto: gguf→llama-cpp, else vllm)")
    sp.add_argument("--llama-runtime", choices=["python", "native"], dest="llama_runtime", help="llama.cpp runtime (native required for TQ3 quants)")
    sp.add_argument("--ctx", type=int, help="llama.cpp context length override (native/TQ3)")
    sp.add_argument("--quant", help="llama.cpp: filter GGUF files by quant substring")
    sp.add_argument("--max-model-len", type=int)
    sp.add_argument("--tp", type=int, dest="tp", help="tensor-parallel-size override")
    sp.add_argument("--pp", type=int, dest="pp", help="pipeline-parallel-size override (use 2 on 4-GPU NVLink-pair rigs)")
    sp.add_argument("--max-num-seqs", type=int, dest="max_num_seqs", help="cap concurrent sequences (autoconfig sets 32 when PP>1)")
    sp.add_argument("--custom-all-reduce", action="store_true", dest="custom_all_reduce", help="opt back IN to vLLM custom AR (default disabled when PP>1 or CUDA_VISIBLE_DEVICES remapped)")
    sp.add_argument("--preset", choices=["general", "code", "multi"], help="workload preset (see club-3090/DUAL_CARD.md)")
    sp.add_argument("--no-tool-calls", action="store_true", help="disable auto tool-call parser")
    sp.add_argument("--reasoning-parser", dest="reasoning_parser", help="vLLM reasoning parser (auto-picked per family; e.g. qwen3, deepseek_r1)")
    sp.add_argument("--no-reasoning-parser", dest="no_reasoning_parser", action="store_true", help="serve without a reasoning parser (thinking stays in content)")
    sp.add_argument("--reasoning-budget", dest="reasoning_budget", type=int, help="llama.cpp thinking-token cap; -1 = unlimited (default)")
    sp.add_argument("--kv-cache-dtype", choices=["fp8", "fp8_e5m2", "fp8_e4m3", "auto", "fp16"], help="override KV cache dtype")
    sp.add_argument("--no-wait", action="store_true", help="don't wait for healthy")
    sp.add_argument("--timeout", type=float, default=600.0)
    sp.add_argument("--preempt", action="store_true", help="stop display-manager + kill non-llmw GPU procs before launching vLLM (needs systemctl perms)")
    sp.add_argument("--dry-run", action="store_true", help="print launch plan JSON and exit without starting the server")
    sp.set_defaults(func=cmd_use)

    sp_stop = sub.add_parser("stop", help="stop the active server (any engine)")
    sp_stop.add_argument("--restore", action="store_true", help="restart display-manager and clear preempt state")
    sp_stop.set_defaults(func=cmd_stop)
    sub.add_parser("status", help="current serving state (any engine)").set_defaults(func=cmd_status)

    sp = sub.add_parser("logs", help="show vLLM log")
    sp.add_argument("-f", "--follow", action="store_true")
    sp.set_defaults(func=cmd_logs)

    sp = sub.add_parser("daemon", help="start the admin daemon")
    sp.add_argument("--detach", action="store_true", help="fork to background")
    sp.set_defaults(func=cmd_daemon)

    sub.add_parser("down", help="stop the admin daemon (and vLLM)").set_defaults(func=cmd_down)

    # `tui`, never `start`: `llmw stop` already stops the model, so a start/stop
    # pair where `stop` kills your model instead of the UI is a foot-gun.
    sp = sub.add_parser("tui", help="keyboard-driven local LM manager (needs the `tui` extra)")
    sp.add_argument("--no-autostart", action="store_true", help="never spawn the daemon; fail if it is down")
    sp.set_defaults(func=cmd_tui)

    sp = sub.add_parser("chat", help="chat with the active model (streaming; no prompt = REPL)")
    sp.add_argument("prompt", nargs="*", help="one-shot prompt; omit to enter REPL")
    sp.add_argument("--system", help="system prompt")
    sp.add_argument("--max-tokens", type=int, default=1024)
    sp.add_argument("--temperature", type=float, default=0.7)
    sp.add_argument("--show-thinking", action="store_true", help="show <think>...</think> traces (hidden by default)")
    sp.set_defaults(func=cmd_chat)

    sp = sub.add_parser("agent", help="tool-calling agent loop over the active model (no prompt = REPL)")
    sp.add_argument("prompt", nargs="*", help="one-shot task; omit to enter the REPL")
    sp.add_argument("--root", help="workspace the tools are fenced to (default: cwd)")
    sp.add_argument("--max-steps", type=int, default=12, help="tool-call budget for one task")
    sp.add_argument("--max-tokens", type=int, default=1024)
    sp.add_argument("--temperature", type=float, default=0.0)
    sp.add_argument("--think", action="store_true", help="let the model emit reasoning (slower)")
    sp.add_argument("--allow-bash", action="store_true",
                    help="give the agent a shell tool; you answer y/n for every command")
    sp.add_argument("--pinball", action="store_true", help="watch the run on the pinball board (needs the `tui` extra)")
    sp.set_defaults(func=cmd_agent)

    sp = sub.add_parser("env", help="print OPENAI_BASE_URL/OPENAI_API_KEY exports for OpenAI-compatible clients")
    sp.add_argument("--bash", action="store_true", help="bash/zsh format (default)")
    sp.add_argument("--fish", action="store_true", help="fish format")
    sp.set_defaults(func=cmd_env)

    sp = sub.add_parser("refresh", help="re-derive catalog entries from on-disk snapshots (size, ctx, dtype)")
    sp.add_argument("repo", nargs="?", help="single repo to refresh; omit for all")
    sp.set_defaults(func=cmd_refresh)

    sp = sub.add_parser("service", help="systemd --user service management (install/uninstall/status/logs)")
    sp.add_argument("action", choices=["install", "uninstall", "status", "logs"])
    sp.add_argument("-f", "--follow", action="store_true", help="follow logs (logs action only)")
    sp.set_defaults(func=cmd_service)

    return p


def _http_text(exc: requests.HTTPError) -> str:
    """The text the daemon gave, on one line."""
    resp = exc.response
    if resp is None:
        return " ".join(str(exc).split())
    try:
        detail = resp.json()["detail"]
    except (ValueError, KeyError, TypeError):
        detail = resp.text or str(exc)
    if not isinstance(detail, str):
        detail = json.dumps(detail)
    return " ".join(detail.split())


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (hardware.NoCard, ServerStateUnknown) as exc:
        print(exc, file=sys.stderr)
        return 1
    except requests.HTTPError as exc:
        print(_http_text(exc), file=sys.stderr)
        return 1
    except HfHubHTTPError as exc:  # pull/use without the daemon
        print(downloader.hub_error(exc, getattr(args, "repo", "the repo"))[1], file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
