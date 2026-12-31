"""Wire dicts → DTOs. Pure: no HTTP client, no filesystem, no Textual.

This is the only module that knows the daemon's payload shapes. Every wire
quirk — missing keys, None telemetry, the `log`/`log_path` rename, GB vs MB —
is absorbed here so widgets depend on `models` alone.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from llmw.tui.models import (
    Baseline,
    DeployPlan,
    DownloadProgress,
    GpuCard,
    GpuProc,
    GpuSnapshot,
    GpuStatic,
    ModelRow,
    ServingState,
)

NOT_DOWNLOADED = "not downloaded — run `llmw pull {repo}`"
UNKNOWN_DOWNLOADED = "downloaded state unknown — daemon predates this build"


def _f(value: Any) -> float | None:
    return None if value is None else float(value)


def _i(value: Any) -> int | None:
    return None if value is None else int(value)


# ---------- /gpu ----------
def gpu_proc(d: Mapping[str, Any]) -> GpuProc:
    return GpuProc(pid=int(d["pid"]), vram_mb=float(d.get("vram_mb") or 0.0))


def gpu_card(d: Mapping[str, Any]) -> GpuCard:
    return GpuCard(
        index=int(d["index"]),
        name=str(d.get("name") or "unknown"),
        gpu_util_pct=_i(d.get("gpu_util_pct")),
        vram_used_gb=_f(d.get("vram_used_gb")),
        vram_total_gb=_f(d.get("vram_total_gb")),
        temp_c=_i(d.get("temp_c")),
        power_w=_f(d.get("power_w")),
        power_limit_w=_f(d.get("power_limit_w")),
        fan_pct=_i(d.get("fan_pct")),
        procs=tuple(gpu_proc(p) for p in d.get("procs") or ()),
        error=d.get("error"),
    )


def gpu_snapshot(payload: Mapping[str, Any]) -> GpuSnapshot:
    return GpuSnapshot(
        gpus=tuple(gpu_card(g) for g in payload.get("gpus") or ()),
        ts=float(payload.get("ts") or 0.0),
        error=payload.get("error"),
    )


# ---------- /hw ----------
def gpu_static(d: Mapping[str, Any]) -> GpuStatic:
    return GpuStatic(
        index=int(d["index"]),
        name=str(d.get("name") or "unknown"),
        uuid=str(d.get("uuid") or ""),
        vram_total_gb=float(d.get("vram_total_gb") or 0.0),
        nvlink_peers=tuple(int(p) for p in d.get("nvlink_peers") or ()),
    )


def gpu_statics(payload: Mapping[str, Any]) -> tuple[GpuStatic, ...]:
    return tuple(gpu_static(g) for g in payload.get("gpus") or ())


# ---------- /status ----------
def serving_state(payload: Mapping[str, Any]) -> ServingState:
    """`running` is the only guaranteed key; `log_path` is the wire's `log`."""
    return ServingState(
        running=bool(payload.get("running")),
        healthy=payload.get("healthy"),
        engine=payload.get("engine"),
        repo=payload.get("repo"),
        pid=_i(payload.get("pid")),
        port=_i(payload.get("port")),
        uptime_s=_f(payload.get("uptime_s")),
        log_path=payload.get("log"),
    )


# ---------- /catalog ----------
def deployability(repo: str, downloaded: bool | None) -> tuple[bool, str | None]:
    """Rendering decision, not backend truth.

    Deploy is refused only for a repo we know is absent: `/serve` would
    silently enter a multi-hour download. Unknown (an older daemon) stays
    enabled with a diagnostic — defaulting it to False would grey out every row
    and explain nothing.
    """
    if downloaded is False:
        return False, NOT_DOWNLOADED.format(repo=repo)
    if downloaded is None:
        return True, UNKNOWN_DOWNLOADED
    return True, None


def model_row(d: Mapping[str, Any]) -> ModelRow:
    repo = str(d["repo"])
    downloaded = d.get("downloaded")
    deployable, reason = deployability(repo, downloaded)
    return ModelRow(
        repo=repo,
        quantization=d.get("quantization"),
        dtype=d.get("dtype"),
        size_gb=_f(d.get("size_gb")),
        context_length=_i(d.get("context_length")),
        is_moe=bool(d.get("is_moe")),
        downloaded=downloaded,
        deployable=deployable,
        blocked_reason=reason,
    )


def model_rows(payload: Mapping[str, Any]) -> tuple[ModelRow, ...]:
    return tuple(model_row(m) for m in payload.get("models") or ())


# ---------- /plan ----------
def deploy_plan(repo: str, payload: Mapping[str, Any]) -> DeployPlan:
    """`repo` comes from the request: the response carries no identity."""
    return DeployPlan(
        repo=repo,
        engine=payload.get("engine"),
        args=tuple(str(a) for a in payload.get("args") or ()),
        env={str(k): str(v) for k, v in (payload.get("env") or {}).items()},
        explanation=tuple(str(e) for e in payload.get("explanation") or ()),
        warnings=tuple(str(w) for w in payload.get("warnings") or ()),
    )


# ---------- /progress ----------
def download_progress(payload: Mapping[str, Any]) -> DownloadProgress:
    return DownloadProgress(
        repo=str(payload.get("repo") or ""),
        size_gb=_f(payload.get("size_gb")),
        files=_i(payload.get("files")),
    )


# ---------- QUIT baseline ----------
def _served_vram_mb(card: GpuCard, serve_pid: int | None) -> float:
    if serve_pid is None:
        return 0.0
    return sum(p.vram_mb for p in card.procs if p.pid == serve_pid)


def pid_attributed(snapshot: GpuSnapshot, pid: int | None) -> bool:
    """True when NVML lists `pid` against at least one GPU.

    NVML does not always list a compute process the instant it has allocated:
    between the model answering `/health` and its pid appearing in
    `nvmlDeviceGetComputeRunningProcesses`, `/gpu` reports the VRAM as used but
    attributes it to nobody. A baseline captured in that window subtracts
    nothing, comes out ~23 GB too high, and makes the QUIT verify pass
    unconditionally — the exact failure the baseline exists to catch.
    """
    if pid is None:
        return False
    return any(proc.pid == pid for card in snapshot.gpus for proc in card.procs)


def baseline(snapshot: GpuSnapshot, serve_pid: int | None) -> Baseline:
    """VRAM per GPU with our own model's usage subtracted out, in MB.

    NVML's per-process figure excludes the CUDA context, so this understates
    what the process really holds — which is why the QUIT check is one-sided
    (`used_after <= baseline + tolerance`), never a symmetric band.
    """
    return Baseline(
        vram_mb=tuple(
            max(0.0, (card.vram_used_mb or 0.0) - _served_vram_mb(card, serve_pid))
            for card in snapshot.gpus
        ),
        serve_pid=serve_pid,
    )


def released(snapshot: GpuSnapshot, base: Baseline, tolerance_mb: float = 256.0) -> bool:
    """True once every GPU is back at or below its baseline."""
    if len(snapshot.gpus) != len(base.vram_mb):
        return False
    return all(
        (card.vram_used_mb or 0.0) <= expected + tolerance_mb
        for card, expected in zip(snapshot.gpus, base.vram_mb)
    )


def gpu_by_index(cards: Sequence[GpuCard], index: int) -> GpuCard | None:
    return next((c for c in cards if c.index == index), None)
