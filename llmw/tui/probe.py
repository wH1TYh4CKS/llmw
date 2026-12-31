"""One question, answered from local facts: *may I start the daemon?*

`daemon.run()` calls `recover.reconcile_on_startup`, which SIGTERMs the process
group of any served model that is alive but not yet answering `/health` — i.e.
exactly a model that is mid-weight-load. Starting the daemon from the TUI can
therefore kill a 91 GB load somebody began 90 seconds ago.

The verdict must be decidable **without** the daemon (that is the whole point:
it runs when the daemon is down, so `/status` is unavailable), so this module
reuses `SubprocessBackend.status()` — ACTIVE_FILE + `os.kill(pid, 0)` + a probe
of the *served model's* own `/health` on its recorded port. No NVML, no fork,
no daemon call. The `/health` probe is the one HTTP call outside `workers.py`;
it is unavoidable — it is the only signal that separates "loading" from "dead"
— and it is injectable so no test touches a socket.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

ALLOW_NO_ACTIVE = "no model holds active.json"
ALLOW_DEAD_PID = "active.json is stale — its pid is gone"
ALLOW_HEALTHY = "the active model answers /health; the daemon's reconcile will leave it alone"
REFUSE_LOADING = (
    "pid {pid} holds active.json and is not answering /health — it may be loading "
    "weights. Starting the daemon now would kill it (recover.reconcile_on_startup). "
    "Wait, or run `llmw daemon` deliberately."
)


@dataclass(frozen=True, slots=True)
class AutostartVerdict:
    allowed: bool
    reason: str
    pid: int | None = None


def _local_status() -> Mapping[str, Any]:
    """Serving state straight from disk + one localhost health probe."""
    from llmw.backends import VllmBackend, get_active_backend

    backend = get_active_backend() or VllmBackend()
    return backend.status()


def autostart_verdict(status: Mapping[str, Any] | None = None,
                      status_fn: Callable[[], Mapping[str, Any]] = _local_status) -> AutostartVerdict:
    """Autostart iff nothing is active, its pid is dead, or it answers /health.

    Only the fourth case — pid alive, not answering — refuses. A dead pid with a
    stale active.json is the *common* case (only the daemon's reconcile or
    `backend.stop()` ever clears the file), so the refusal wording must not be
    reused for it.
    """
    payload = status if status is not None else status_fn()
    if not payload.get("running"):
        # Both "no active.json" and "its pid is dead" arrive as running=False;
        # the presence of a pid is what distinguishes them, for the message only.
        pid = payload.get("pid")
        return AutostartVerdict(True, ALLOW_DEAD_PID if pid else ALLOW_NO_ACTIVE, pid)

    pid = payload.get("pid")
    if payload.get("healthy") is True:
        return AutostartVerdict(True, ALLOW_HEALTHY, pid)
    return AutostartVerdict(False, REFUSE_LOADING.format(pid=pid), pid)
