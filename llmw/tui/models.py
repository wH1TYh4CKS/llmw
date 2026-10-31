"""DTOs crossing the TUI's layers. Pure data — no I/O, no UI, no wire dicts.

Unit convention: **every VRAM number in this package is MB (float)**, except
the two fields whose names say `_gb` and which mirror the wire verbatim
(`GpuCard.vram_used_gb`, `GpuCard.vram_total_gb`). The wire mixes units —
`vram_used_gb` is GB rounded to 2 dp, `procs[].vram_mb` is MB — so `glue`
converts at the boundary and `Baseline` arithmetic never mixes them.

Everything is frozen: widgets cannot mutate shared state, torn reads are
impossible, and field drift fails in tests rather than as a runtime KeyError.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Generic, TypeVar

T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class GpuProc:
    """One compute process on one GPU. `vram_mb` arrives as an unrounded float."""

    pid: int
    vram_mb: float


@dataclass(frozen=True, slots=True)
class GpuCard:
    """Live telemetry for one GPU. Every optional field is None when NVML
    refused that query; `error` is set when the handle itself was unreachable."""

    index: int
    name: str
    gpu_util_pct: int | None
    vram_used_gb: float | None
    vram_total_gb: float | None
    temp_c: int | None
    power_w: float | None
    power_limit_w: float | None
    fan_pct: int | None
    procs: tuple[GpuProc, ...] = ()
    error: str | None = None

    @property
    def vram_used_mb(self) -> float | None:
        return None if self.vram_used_gb is None else self.vram_used_gb * 1024


@dataclass(frozen=True, slots=True)
class GpuSnapshot:
    """One `/gpu` response. `error` is set when the daemon has no NVML at all."""

    gpus: tuple[GpuCard, ...]
    ts: float
    error: str | None = None


@dataclass(frozen=True, slots=True)
class GpuStatic:
    """Facts that never change while the rig is up. Fetched once from `/hw`;
    `nvlink_peers` has no other source — `/gpu` does not carry it."""

    index: int
    name: str
    uuid: str
    vram_total_gb: float
    nvlink_peers: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class ServingState:
    """`/status`. When nothing is active the payload is `{"running": false}`
    alone, so every field but `running` must default.

    `log_path` is the wire's `log` key; `engine` distinguishes vllm from
    llama-cpp (the engines share one active slot)."""

    running: bool
    healthy: bool | None = None
    engine: str | None = None
    repo: str | None = None
    pid: int | None = None
    port: int | None = None
    uptime_s: float | None = None
    log_path: str | None = None


@dataclass(frozen=True, slots=True)
class ModelRow:
    """One catalog entry, as the MODEL LIST renders it.

    `downloaded` is tri-state: True/False from the daemon, None when the daemon
    predates the `/catalog` change that composes the field. None means unknown,
    not absent — the row stays deployable and says so.
    """

    repo: str
    quantization: str | None = None
    dtype: str | None = None
    size_gb: float | None = None
    context_length: int | None = None
    is_moe: bool = False
    downloaded: bool | None = None
    deployable: bool = True
    blocked_reason: str | None = None


@dataclass(frozen=True, slots=True)
class DeployPlan:
    """`/plan`. `repo` is threaded from the request — the response cannot
    identify itself."""

    repo: str
    engine: str | None = None
    args: tuple[str, ...] = ()
    env: dict[str, str] = field(default_factory=dict)
    explanation: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class LogTail:
    """A seek-tail window over one log file. The offset belongs to the path:
    when the path changes, the offset resets to 0."""

    path: str
    lines: tuple[str, ...] = ()
    offset: int = 0


@dataclass(frozen=True, slots=True)
class DownloadProgress:
    """`/progress`. Live whenever `/serve` was handed a repo that is absent."""

    repo: str
    size_gb: float | None = None
    files: int | None = None


@dataclass(frozen=True, slots=True)
class Baseline:
    """VRAM the rig should return to once our model is gone.

    Not "VRAM at launch": if a model is already serving, that would include its
    own VRAM and the QUIT verify would pass even against a silently failed stop.
    Per GPU: VRAM at launch **minus** the VRAM attributed to `serve_pid`.
    """

    vram_mb: tuple[float, ...]
    serve_pid: int | None = None


@dataclass(frozen=True, slots=True)
class Ok(Generic[T]):
    value: T

    @property
    def ok(self) -> bool:
        return True


@dataclass(frozen=True, slots=True)
class Err:
    code: str
    message: str

    @property
    def ok(self) -> bool:
        return False


Result = Ok[T] | Err
