"""GPU-process preemption for `llmw use --preempt`.

Stops display-manager (Xorg/Wayland) and kills lingering compute processes
holding VRAM, so vLLM can start clean on contended GPUs. Records the prior
state to data/preempt-state.json so `llmw stop --restore` can re-enable the
display manager afterwards.

NOT default. Opt-in flag. Won't touch llmw's own daemon/vLLM PIDs.

Caveats:
- Stopping system services (display-manager) typically needs polkit or sudo.
  We try `systemctl stop` first; if it errors, fall back to `sudo -n`.
- Don't run while a 2nd Xorg is mid-launch on NVIDIA GPUs — hard freeze risk.
- After preempt, wait until `nvidia-smi --query-compute-apps` returns empty
  before spawning vLLM.
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import IO, Any

from llmw.config import DATA_DIR

PREEMPT_STATE_PATH: Path = DATA_DIR / "preempt-state.json"

# System units we will stop (best-effort) and remember for restore.
DM_CANDIDATES = (
    "display-manager.service",
    "gdm.service",
    "lightdm.service",
    "sddm.service",
    "ly.service",
)


@dataclass
class PreemptRecord:
    ts: float
    stopped_units: list[str] = field(default_factory=list)
    killed_pids: list[dict[str, Any]] = field(default_factory=list)
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _systemctl(*args: str) -> tuple[int, str]:
    if not shutil.which("systemctl"):
        return 127, "systemctl not found"
    r = subprocess.run(
        ["systemctl", *args],
        capture_output=True, text=True, timeout=15,
    )
    return r.returncode, (r.stdout + r.stderr).strip()


def _systemctl_with_sudo(*args: str) -> tuple[int, str]:
    rc, out = _systemctl(*args)
    if rc == 0:
        return rc, out
    # Try non-interactive sudo as fallback.
    if shutil.which("sudo"):
        r = subprocess.run(
            ["sudo", "-n", "systemctl", *args],
            capture_output=True, text=True, timeout=15,
        )
        return r.returncode, (r.stdout + r.stderr).strip()
    return rc, out


def _active_units(units: tuple[str, ...]) -> list[str]:
    active: list[str] = []
    for u in units:
        rc, _ = _systemctl("is-active", "--quiet", u)
        if rc == 0:
            active.append(u)
    return active


def _gpu_compute_pids() -> list[dict[str, Any]]:
    """Return list of {pid, name, vram_mb, gpu_index} from nvidia-smi."""
    return _read_gpu_pids()[0]


def _query_gpu_pids() -> list[dict[str, Any]] | None:
    """The card programs from nvidia-smi; None when it cannot tell."""
    procs, known = _read_gpu_pids()
    return procs if known else None


def _read_gpu_pids() -> tuple[list[dict[str, Any]], bool]:
    """The programs that could be read, and whether that is all of them."""
    if not shutil.which("nvidia-smi"):
        return [], False
    r = subprocess.run(
        ["nvidia-smi",
         "--query-compute-apps=pid,process_name,used_memory,gpu_uuid",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=10,
    )
    procs: list[dict[str, Any]] = []
    known = r.returncode == 0
    for line in r.stdout.splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        try:
            pid = int(parts[0]) if len(parts) >= 3 else 0
        except ValueError:
            pid = 0
        if pid <= 0:  # a line that cannot be read may be a program on a card
            known = False
            continue
        try:
            vram_mb = float(parts[2])
        except ValueError:
            vram_mb = 0.0
        procs.append({"pid": pid, "name": parts[1], "vram_mb": vram_mb})
    return procs, known


def _exclude_self_pids() -> set[int]:
    """PIDs we must never kill: this process + admin daemon + active vLLM."""
    keep: set[int] = {os.getpid(), os.getppid()}
    try:
        from llmw.config import PID_FILE
        keep.add(int(PID_FILE.read_text().strip()))
    except (ImportError, OSError, ValueError):
        pass
    try:
        from llmw.backends.base import SubprocessBackend
        pid, gone, _ = SubprocessBackend._serve_record()
        if pid and not gone:
            keep.add(pid)
        state = SubprocessBackend._read_active()  # creates no folder
        if state and state.pid:
            keep.add(int(state.pid))
    except Exception:
        pass
    return keep


def _kill_pid(pid: int, grace_s: float = 5.0) -> bool:
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    deadline = time.time() + grace_s
    while time.time() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.2)
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    return True


def _wait_gpus_clear(exclude: set[int], timeout_s: float = 15.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        procs = [p for p in _gpu_compute_pids() if p["pid"] not in exclude]
        if not procs:
            return True
        time.sleep(0.5)
    return False


RESTORE_WAIT_S = 15.0  # a server that was just stopped needs a moment to let go of its cards


def _card_holders() -> tuple[list[str], list[str]]:
    """Why the desktop may not start, and the commands that change that.

    Both are empty only when it is proven that no program holds an NVIDIA card and no llmw
    server lives; anything unknown is listed."""
    from llmw.backends.base import SubprocessBackend
    deadline = time.time() + RESTORE_WAIT_S
    while True:
        servers, unknown = SubprocessBackend.server_state()
        try:
            procs = _query_gpu_pids()
        except (OSError, ValueError, subprocess.SubprocessError):
            procs = None
        if servers or unknown or procs == [] or time.time() >= deadline:
            break
        time.sleep(0.5)
    state = SubprocessBackend._read_active()  # creates no folder
    recorded = state.pid if state else None
    holders: list[str] = []
    commands: list[str] = []
    for pid, name in servers.items():  # a loading server may not be listed by nvidia-smi yet
        holders.append(f"llmw server pid={pid} {name}")
        commands.append("llmw stop" if pid == recorded else f"kill {pid}")
    for path, why in unknown:
        holders.append(f"unknown: {path} {why}")
        if "llmw stop" not in commands:
            commands.append("llmw stop")  # clears the file, or says why it cannot
    others: list[int] = []
    never = {os.getpid()}  # with init: not in a kill line, though listed as holders
    try:
        from llmw.config import PID_FILE
        never.add(int(PID_FILE.read_text().strip()))  # the llmw daemon
    except (OSError, ValueError):
        pass
    for p in procs or []:
        holders.append(f"pid={p['pid']} name={p['name']} vram={p['vram_mb']:.0f}MB")
        try:
            ours = os.getpgid(p["pid"]) in servers
        except OSError:
            ours = False
        if not ours and p["pid"] > 1 and p["pid"] not in never:
            others.append(p["pid"])
    if others:
        commands.append("kill " + " ".join(map(str, others)))
    if procs is None:
        holders.append("unknown: nvidia-smi did not answer or gave a line that cannot be read, "
                       "so the cards count as held")
        commands.append("nvidia-smi")
    return holders, commands + ["llmw stop --restore"] if holders else []


def _say(text: str, *, err: bool = False) -> None:
    try:
        print(text, file=sys.stderr if err else sys.stdout)
    except OSError:  # the terminal is gone; the restore goes on
        pass


def _saved_units() -> list[str]:
    """Units an earlier preempt stopped and nothing has started again."""
    if not PREEMPT_STATE_PATH.is_file():
        return []
    try:
        return _read_units()
    except (OSError, ValueError, RecursionError):
        _say(f"[preempt] WARN {PREEMPT_STATE_PATH} is damaged; what an earlier preempt stopped is lost", err=True)
        return []


def _read_units() -> list[str]:
    """The units in the state file; ValueError when it is not what preempt() writes."""
    data = json.loads(PREEMPT_STATE_PATH.read_text("utf-8"))
    units = data.get("stopped_units") if isinstance(data, dict) else None
    if not isinstance(units, list) or not all(isinstance(u, str) and u for u in units):
        raise ValueError("no list of units")
    return units


def preview() -> list[str]:
    """What preempt() would stop and end. Reads only."""
    keep = _exclude_self_pids()
    lines = [f"would stop {u}" for u in _active_units(DM_CANDIDATES)]
    lines += [f"would end pid={p['pid']} name={p['name']} vram={p['vram_mb']:.0f}MB"
              for p in _gpu_compute_pids() if p["pid"] not in keep]
    return lines or ["would stop and end nothing"]


def _save_state(record: PreemptRecord) -> None:
    PREEMPT_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    PREEMPT_STATE_PATH.write_text(
        json.dumps(record.to_dict(), indent=2), encoding="utf-8",
    )


def preempt(verbose: bool = True) -> PreemptRecord:
    """Stop display-manager + kill non-llmw GPU procs. Returns record for restore.

    Persists state to PREEMPT_STATE_PATH so restore() can reverse.
    """
    record = PreemptRecord(ts=time.time(), stopped_units=_saved_units())
    keep = _exclude_self_pids()

    units = _active_units(DM_CANDIDATES)
    for u in units:
        if u not in record.stopped_units:
            record.stopped_units.append(u)
        _save_state(record)  # before the stop, so an interrupted preempt can be undone
        rc, msg = _systemctl_with_sudo("stop", u)
        if rc == 0:
            if verbose:
                print(f"[preempt] stopped {u}")
        else:
            record.stopped_units.remove(u)
            if verbose:
                print(f"[preempt] WARN failed to stop {u}: {msg}")

    procs = [p for p in _gpu_compute_pids() if p["pid"] not in keep]
    for p in procs:
        ok = _kill_pid(p["pid"])
        record.killed_pids.append({**p, "killed": ok})
        if verbose:
            mark = "killed" if ok else "FAILED"
            print(f"[preempt] {mark} pid={p['pid']} name={p['name']} vram={p['vram_mb']:.0f}MB")

    cleared = _wait_gpus_clear(keep, timeout_s=15.0)
    if not cleared:
        record.note = "GPUs not fully cleared after 15s — vLLM may OOM."
        if verbose:
            print(f"[preempt] WARN {record.note}")

    _save_state(record)
    return record


def lock() -> IO | None:
    """One `use --preempt` or give-back at a time: the open lock file, or None when it is taken."""
    from llmw import config
    from llmw.backends.base import lock_file
    return lock_file(config.RUN_DIR / "preempt.lock", wait=False)


def lock_problem(exc: OSError) -> str:
    from llmw import config
    from llmw.backends.base import _lock_line
    return _lock_line(config.RUN_DIR / "preempt.lock", exc)


def restore(verbose: bool = True, held: IO | None = None) -> dict[str, Any]:
    """Re-start whatever preempt() stopped. Idempotent; no-op if no state file.

    Starts nothing while a program holds an NVIDIA card: the state file is kept
    and the result says what holds the cards. Starts nothing either while a `use --preempt`
    runs; that command passes its own lock as `held`.
    """
    if not PREEMPT_STATE_PATH.is_file():
        return {"restored": False, "reason": "no preempt state file"}
    try:
        mine = None if held else lock()
    except OSError as exc:
        reason = lock_problem(exc) + "; then run: llmw stop --restore"
        if verbose:
            _say(f"[restore] nothing was started: {reason}", err=True)
        return {"restored": False, "reason": reason, "damaged": True}
    if not (held or mine):
        reason = ("a llmw use --preempt or stop --restore is running, so nothing was started; "
                  "once it has ended, run: llmw stop --restore")
        if verbose:
            _say(f"[restore] {reason}", err=True)
        return {"restored": False, "reason": reason, "busy": True}
    try:
        return _start_units(verbose)
    finally:
        if mine:
            mine.close()


def _start_units(verbose: bool) -> dict[str, Any]:
    """restore() under the lock."""
    try:
        units = _read_units()
    except (OSError, ValueError, RecursionError):
        reason = (f"{PREEMPT_STATE_PATH} is damaged or cannot be read, so nothing was started; "
                  "start the desktop with systemctl, then remove the file")
        if verbose:
            _say(f"[restore] {reason}", err=True)
        return {"restored": False, "reason": reason, "damaged": True}
    holders, commands = _card_holders() if units else ([], [])
    if holders:
        if verbose:
            for line in ["the desktop is NOT started: a desktop that starts while a program holds",
                         "an NVIDIA card can reset the machine.", "holding the cards, or unknown:",
                         *(f"  {h}" for h in holders), "to go on, run:", *(f"  {c}" for c in commands)]:
                _say(f"[restore] {line}", err=True)
        return {"restored": False, "reason": "the cards are not known to be free",
                "holding": holders, "next": commands}
    started: list[str] = []
    failed: list[dict[str, str]] = []
    for u in units:
        rc, msg = _systemctl_with_sudo("start", u)
        if rc == 0:
            started.append(u)
            if verbose:
                _say(f"[restore] started {u}")
        else:
            failed.append({"unit": u, "error": msg})
            if verbose:
                _say(f"[restore] WARN failed to start {u}: {msg}")
    try:
        PREEMPT_STATE_PATH.unlink()
    except OSError:
        pass
    return {"restored": True, "started": started, "failed": failed}
