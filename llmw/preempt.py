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
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Any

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
    if not shutil.which("nvidia-smi"):
        return []
    r = subprocess.run(
        ["nvidia-smi",
         "--query-compute-apps=pid,process_name,used_memory,gpu_uuid",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=10,
    )
    procs: list[dict[str, Any]] = []
    for line in r.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        try:
            vram_mb = float(parts[2])
        except ValueError:
            vram_mb = 0.0
        procs.append({"pid": pid, "name": parts[1], "vram_mb": vram_mb})
    return procs


def _exclude_self_pids() -> set[int]:
    """PIDs we must never kill: this process + admin daemon + active vLLM."""
    keep: set[int] = {os.getpid(), os.getppid()}
    try:
        from llmw.config import PID_FILE, SERVE_PID_FILE
        for f in (PID_FILE, SERVE_PID_FILE):
            if f.is_file():
                try:
                    keep.add(int(f.read_text().strip()))
                except (OSError, ValueError):
                    pass
    except ImportError:
        pass
    try:
        from llmw.backends.base import SubprocessBackend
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
    record = PreemptRecord(ts=time.time())
    keep = _exclude_self_pids()

    units = _active_units(DM_CANDIDATES)
    for u in units:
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


def restore(verbose: bool = True) -> dict[str, Any]:
    """Re-start whatever preempt() stopped. Idempotent; no-op if no state file."""
    if not PREEMPT_STATE_PATH.is_file():
        return {"restored": False, "reason": "no preempt state file"}
    try:
        data = json.loads(PREEMPT_STATE_PATH.read_text("utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"restored": False, "reason": f"unreadable state: {exc}"}
    started: list[str] = []
    failed: list[dict[str, str]] = []
    for u in data.get("stopped_units", []):
        rc, msg = _systemctl_with_sudo("start", u)
        if rc == 0:
            started.append(u)
            if verbose:
                print(f"[restore] started {u}")
        else:
            failed.append({"unit": u, "error": msg})
            if verbose:
                print(f"[restore] WARN failed to start {u}: {msg}")
    try:
        PREEMPT_STATE_PATH.unlink()
    except OSError:
        pass
    return {"restored": True, "started": started, "failed": failed}
