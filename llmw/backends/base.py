"""Shared subprocess lifecycle for serving backends (vLLM / llama.cpp).

Owns everything engine-independent: spawn, stop, health-poll, active-state
persistence. Subclasses supply only the per-engine bits:

    engine            name written to ACTIVE_FILE
    build_command()   full argv for Popen
    parse_metrics()   engine-specific stats (always includes engine/running)
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

from llmw.config import ACTIVE_FILE, LOG_DIR, RUN_DIR, SERVE_PID_FILE, SERVE_PORT, ensure_dirs
from llmw.tokens import mask_args, open_private


@dataclass
class ActiveState:
    repo: str
    pid: int
    port: int
    log_path: str
    started_at: float
    args: list[str]
    engine: str = "vllm"

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo": self.repo,
            "pid": self.pid,
            "port": self.port,
            "log_path": self.log_path,
            "started_at": self.started_at,
            "args": mask_args(self.args),
            "engine": self.engine,
        }


class SubprocessBackend:
    engine = "unknown"

    def __init__(self) -> None:
        ensure_dirs()
        self._lock = threading.Lock()

    # -------- state helpers --------
    def _write_active(self, state: ActiveState | None) -> None:
        if state is None:
            ACTIVE_FILE.unlink(missing_ok=True)
            return
        ACTIVE_FILE.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix="active.", suffix=".json", dir=str(ACTIVE_FILE.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(state.to_dict(), f, indent=2)
            os.replace(tmp, ACTIVE_FILE)
        except Exception:
            Path(tmp).unlink(missing_ok=True)
            raise

    @staticmethod
    def _read_active() -> ActiveState | None:
        if not ACTIVE_FILE.is_file():
            return None
        try:
            data = json.loads(ACTIVE_FILE.read_text("utf-8"))
            known = {f for f in ActiveState.__dataclass_fields__}
            return ActiveState(**{k: v for k, v in data.items() if k in known})
        except Exception:
            return None

    @staticmethod
    def _pid_alive(pid: int) -> bool:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        try:
            with open(f"/proc/{pid}/status", "r") as f:
                for line in f:
                    if line.startswith("State:"):
                        return not line.split(maxsplit=2)[1].startswith("Z")
        except FileNotFoundError:
            return False
        return True

    # -------- subprocess lifecycle --------
    def start(
        self,
        repo: str,
        args: list[str],
        *,
        port: int | None = None,
        replace: bool = True,
        env_extra: dict[str, str] | None = None,
        binary: str | None = None,
    ) -> ActiveState:
        with self._lock:
            existing = self._read_active()
            if existing and self._pid_alive(existing.pid):
                if not replace:
                    raise RuntimeError(f"{existing.engine} already serving {existing.repo} (pid {existing.pid})")
                self._stop_locked(existing)
            actual_port = port or _extract_port(args) or SERVE_PORT
            log_path = LOG_DIR / f"{self.engine}-{int(time.time())}.log"
            env = build_subprocess_env(extra=env_extra or None)
            cmd = self.build_command(args, binary=binary)
            with open_private(log_path) as log:
                proc = subprocess.Popen(
                    cmd,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=env,
                    start_new_session=True,
                    cwd=str(RUN_DIR),
                )
            SERVE_PID_FILE.write_text(str(proc.pid), encoding="utf-8")
            state = ActiveState(
                repo=repo, pid=proc.pid, port=actual_port, engine=self.engine,
                log_path=str(log_path), started_at=time.time(), args=list(args),
            )
            self._write_active(state)
            return state

    def stop(self, timeout: float = 30.0) -> bool:
        with self._lock:
            state = self._read_active()
            if state is None:
                return False
            return self._stop_locked(state, timeout=timeout)

    def _stop_locked(self, state: ActiveState, timeout: float = 30.0) -> bool:
        if not self._pid_alive(state.pid):
            self._write_active(None)
            if SERVE_PID_FILE.exists():
                SERVE_PID_FILE.unlink()
            return True
        try:
            os.killpg(os.getpgid(state.pid), signal.SIGTERM)
        except ProcessLookupError:
            self._write_active(None)
            return True
        deadline = time.time() + timeout
        while time.time() < deadline and self._pid_alive(state.pid):
            time.sleep(0.5)
        if self._pid_alive(state.pid):
            try:
                os.killpg(os.getpgid(state.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
        self._write_active(None)
        if SERVE_PID_FILE.exists():
            SERVE_PID_FILE.unlink()
        return True

    # -------- status / health --------
    def status(self) -> dict[str, Any]:
        state = self._read_active()
        if state is None:
            return {"running": False, "engine": self.engine}
        alive = self._pid_alive(state.pid)
        health = None
        if alive:
            try:
                r = requests.get(f"http://127.0.0.1:{state.port}/health", timeout=2)
                health = r.status_code == 200
            except requests.RequestException:
                health = False
        return {
            "running": alive,
            "healthy": health,
            "engine": state.engine,
            "repo": state.repo,
            "pid": state.pid,
            "port": state.port,
            "uptime_s": time.time() - state.started_at,
            "log": state.log_path,
        }

    def wait_healthy(self, port: int, timeout: float = 600.0) -> bool:
        """Poll /health until 200 or timeout. Model load can take minutes."""
        deadline = time.time() + timeout
        url = f"http://127.0.0.1:{port}/health"
        while time.time() < deadline:
            try:
                r = requests.get(url, timeout=3)
                if r.status_code == 200:
                    return True
            except requests.RequestException:
                pass
            state = self._read_active()
            if state and not self._pid_alive(state.pid):
                return False
            time.sleep(2)
        return False

    # -------- subclasses --------
    def build_command(self, args: list[str], binary: str | None = None) -> list[str]:
        raise NotImplementedError

    def parse_metrics(self, state: ActiveState) -> dict[str, Any]:
        raise NotImplementedError

    def metrics(self) -> dict[str, Any]:
        state = self._read_active()
        if state is None or not self._pid_alive(state.pid):
            return {"available": False, "engine": self.engine}
        return self.parse_metrics(state)


def build_subprocess_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    from llmw.env import build_subprocess_env as _build
    return _build(extra=extra)


def _extract_port(args: list[str]) -> int | None:
    for i, a in enumerate(args):
        if a in ("--port", "-p") and i + 1 < len(args):
            try:
                return int(args[i + 1])
            except ValueError:
                return None
    return None