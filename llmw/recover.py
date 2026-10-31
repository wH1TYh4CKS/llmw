"""Startup reconciliation — verify active.json matches reality, clear stale state.

Called once when the admin daemon's FastAPI app starts up. Without this, a
server power-cycle leaves a stale `data/run/active.json` claiming vLLM is
running on a pid that no longer exists, causing /status to lie and /serve
to refuse to start a new model.
"""
from __future__ import annotations

import logging
import os
import signal
import socket
from typing import Any

import requests

from llmw.backends.base import SubprocessBackend
from llmw.config import SERVE_PID_FILE

log = logging.getLogger("llmw.recover")


def _port_open(port: int, host: str = "127.0.0.1", timeout: float = 0.5) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(timeout)
        try:
            s.connect((host, port))
            return True
        except OSError:
            return False


def _vllm_health(port: int) -> bool:
    try:
        r = requests.get(f"http://127.0.0.1:{port}/health", timeout=2)
        return r.status_code == 200
    except requests.RequestException:
        return False


def reconcile_on_startup(backend: SubprocessBackend) -> dict[str, Any]:
    state = backend._read_active()
    if state is None:
        return {"action": "none", "reason": "no active.json"}

    pid_alive = SubprocessBackend._pid_alive(state.pid)
    port_listening = _port_open(state.port) if pid_alive else False
    health_ok = _vllm_health(state.port) if port_listening else False

    if pid_alive and health_ok:
        return {"action": "kept", "repo": state.repo, "pid": state.pid, "port": state.port}

    if pid_alive and not health_ok:
        try:
            os.killpg(os.getpgid(state.pid), signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass

    backend._write_active(None)
    SERVE_PID_FILE.unlink(missing_ok=True)
    return {
        "action": "cleared",
        "stale_repo": state.repo,
        "stale_pid": state.pid,
        "pid_alive": pid_alive,
        "port_listening": port_listening,
        "health_ok": health_ok,
    }
