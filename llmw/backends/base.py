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
import re
import shlex
import signal
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

import requests

from llmw.config import (
    ACTIVE_FILE,
    LOG_DIR,
    RUN_DIR,
    SERVE_PID_FILE,
    SERVE_PORT,
    ensure_dirs,
)
from llmw.tokens import mask_args, open_private

try:
    import fcntl
except ImportError:  # no flock: nothing is locked
    fcntl = None

STARTING = "starting"  # in serve.pid from before a server is spawned until its number is known
KILL_WAIT_S = 5.0  # how long a killed server may take to be gone
START_LOCK = "start.lock"  # held while start() runs, so `stop` does not clear its mark
_BOOT_ID = re.compile(r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}")


def lock_file(path: Path, *, wait: bool) -> IO | None:
    """The open file that holds an exclusive flock on `path` (close it to let go); None when taken."""
    path.parent.mkdir(parents=True, exist_ok=True)
    f = open(path, "a")
    if fcntl:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        except BlockingIOError:
            f.close()
            return None
        except BaseException:
            f.close()
            raise
    return f


def _lock_line(path: Path, exc: OSError) -> str:
    return (f"{path} cannot be opened ({type(exc).__name__}); "
            f"run: sudo rm -r {shlex.quote(str(path))}")


def _start_lock() -> IO:
    try:
        return lock_file(RUN_DIR / START_LOCK, wait=True)
    except OSError as exc:
        raise ServerStateUnknown("no server started: " + _lock_line(RUN_DIR / START_LOCK, exc)) from None


def _boot_id() -> str:
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        return ""


def _start_time(pid: int) -> str:
    """When the process with this number started, in ticks since boot; "" when there is none."""
    try:
        with open(f"/proc/{pid}/stat", "rb") as f:
            return f.read().rsplit(b")", 1)[1].split()[19].decode()
    except (OSError, IndexError):
        return ""


def _other_boot(boot: str, now: str) -> bool:
    return bool(now) and bool(_BOOT_ID.fullmatch(boot)) and boot != now


def _mark() -> str:
    boot = _boot_id()
    return f"{STARTING} {boot}" if boot else STARTING


def _record(pid: int) -> str:
    boot, start = _boot_id(), _start_time(pid)
    return f"{pid} {boot} {start}" if boot and start else str(pid)


def _members(pid: int):
    """(number, group, session, terminal) of what runs as `pid` or in the process group it leads."""
    try:
        entries = os.listdir("/proc")
    except OSError:
        return
    for entry in entries:
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/stat", "rb") as f:
                fields = f.read().rsplit(b")", 1)[1].split()  # state ppid pgrp session tty
        except (OSError, IndexError):
            continue
        if len(fields) > 4 and fields[0] != b"Z" and pid in (int(entry), int(fields[2])):
            yield int(entry), int(fields[2]), int(fields[3]), int(fields[4])


def _program(pid: int) -> int:
    """The number of the program `pid` belongs to: another one when `pid` is a thread's number."""
    try:
        with open(f"/proc/{pid}/status", "rb") as f:
            for line in f:
                if line.startswith(b"Tgid:"):
                    return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return pid


def _mine(pid: int) -> bool:
    try:
        return os.stat(f"/proc/{pid}").st_uid == os.getuid()
    except OSError:
        return False


def _cwd(pid: int) -> str | None:
    try:
        return os.readlink(f"/proc/{pid}/cwd")
    except OSError:
        return None


def _argv(pid: int) -> list[str]:
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return f.read().decode(errors="replace").split("\0")
    except OSError:
        return []


def _model_server(argv: list[str]) -> bool:
    """A command that serves a model, whoever started it."""
    modules = ("vllm.entrypoints.openai.api_server", "vllm.entrypoints.api_server", "llama_cpp.server")
    binaries = {"llama-server", os.path.basename(os.environ.get("LLMW_LLAMA_BINARY") or "llama-server")}
    return any(a in modules or os.path.basename(a) in binaries
               or (os.path.basename(a) == "vllm" and argv[i + 1:i + 2] == ["serve"])
               for i, a in enumerate(argv))


def _may_be_server(pid: int) -> bool:
    """A live process of this user that works in data/run, or serves a model."""
    run_dir = os.path.realpath(RUN_DIR)
    return any(_mine(n) and (_cwd(n) == run_dir or _model_server(_argv(n))) for n, *_ in _members(pid))


def _clearly_no_server(pid: int) -> bool:
    """Something runs under this number, and none of it can be a server llmw started."""
    run_dir, program = os.path.realpath(RUN_DIR), _program(pid)
    found = [program] if program != pid else [n for n, *_ in _members(pid)]

    def may_serve(n: int) -> bool:
        argv = _argv(n)
        if _model_server(argv):
            return True
        cwd = _cwd(n) if _mine(n) else ""
        return cwd == run_dir or (cwd is None and not any(argv))  # nothing to judge it by

    return bool(found) and not any(map(may_serve, found))


def _parse_record(text: str) -> tuple[int, bool, bool]:
    """serve.pid as (number or 0, this file no longer speaks of a live server, bare number).

    It holds "pid boot start", the older bare "pid", or the mark "starting boot". A boot or start
    time that does not fit a process that may be a server leaves it unknown (number 0)."""
    parts, now = text.split(), _boot_id()
    if parts[:1] == [STARTING]:
        return 0, len(parts) == 2 and _other_boot(parts[1], now), False
    if len(parts) not in (1, 3) or not (parts[0].isascii() and parts[0].isdigit()):
        return 0, False, False
    pid = int(parts[0])
    if pid <= 1:
        return 0, False, False
    if len(parts) == 1:
        return pid, False, True
    boot, start = parts[1], parts[2]
    formed = bool(_BOOT_ID.fullmatch(boot)) and start.isdigit()
    other = _other_boot(boot, now)
    current = _start_time(pid)  # another process may have the number now
    if formed and not other and not (current and current != start):
        return pid, False, False
    if _may_be_server(pid) or not (formed or other):
        return 0, False, False
    return pid, True, False


class ServerStateUnknown(RuntimeError):
    """A server may live that the saved state does not name; nothing is started on top of it."""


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
    def _parse_active(text: str) -> ActiveState | None:
        try:
            data = json.loads(text)
            known = {f for f in ActiveState.__dataclass_fields__}
            state = ActiveState(**{k: v for k, v in data.items() if k in known})
        except Exception:
            return None
        return state if type(state.pid) is int and state.pid > 1 else None

    @classmethod
    def _read_active(cls) -> ActiveState | None:
        if not ACTIVE_FILE.is_file():
            return None
        try:
            return cls._parse_active(ACTIVE_FILE.read_text("utf-8"))
        except (OSError, ValueError):
            return None

    @classmethod
    def server_state(cls) -> tuple[dict[int, str], list[tuple[Path, str]]]:
        """The llmw servers that live ({pid: name}) and the files that leave it unknown.

        No server lives only when both are empty."""
        live: dict[int, str] = {}
        unknown: list[tuple[Path, str]] = []
        named: dict[Path, int] = {}
        for path in (ACTIVE_FILE, SERVE_PID_FILE):
            try:
                text = path.read_text("utf-8")
            except FileNotFoundError:
                continue
            except (OSError, ValueError) as exc:
                unknown.append((path, f"cannot be read ({type(exc).__name__})"))
                continue
            if path == ACTIVE_FILE:
                state = cls._parse_active(text)
                pid, name = (state.pid, f"repo={state.repo}") if state else (0, "")
            else:
                pid, gone, _ = _parse_record(text)
                name = "repo=unknown"
                if gone:
                    continue
            if pid <= 1:
                why = "names no server: damaged, or a server start did not finish"
                unknown.append((path, why))
                continue
            alive = cls._recorded_alive(pid)
            if alive:
                live.setdefault(pid, name)
            if alive or path == ACTIVE_FILE or not cls._leftover(pid):
                named[path] = pid
        if len(set(named.values())) > 1:
            unknown.append((SERVE_PID_FILE, f"names another server than {ACTIVE_FILE.name}"))
        return live, unknown

    @classmethod
    def _serve_record(cls) -> tuple[int, bool, bool]:
        try:
            return _parse_record(SERVE_PID_FILE.read_text("utf-8"))
        except (OSError, ValueError):
            return 0, False, False

    @classmethod
    def _leftover(cls, pid: int) -> bool:
        """serve.pid holds this number from before (another boot or start time, or the older bare
        number), and what runs under it now is clearly no llmw server."""
        number, gone, bare = cls._serve_record()
        return number == pid and (gone or bare) and _clearly_no_server(pid)

    @classmethod
    def _recorded_alive(cls, pid: int) -> bool:
        """_server_alive for a number read from a file."""
        return not cls._leftover(pid) and cls._server_alive(pid)

    @classmethod
    def _proven(cls, pid: int) -> bool:
        """It is a server llmw started: serve.pid has its number with the boot and start time it
        has now, or it runs detached from any terminal in data/run. Only such a one is ended or
        named in a kill command."""
        from llmw.config import PID_FILE
        try:
            record = SERVE_PID_FILE.read_text("utf-8").split()
        except (OSError, ValueError):
            record = []
        start = _start_time(pid)
        if start and record == [str(pid), _boot_id(), start]:
            return True
        never = {os.getpid(), os.getppid()}
        try:
            never.add(int(PID_FILE.read_text().strip()))
        except (OSError, ValueError):
            pass
        run_dir = os.path.realpath(RUN_DIR)
        return any(n not in never and not tty and group == session and _mine(n) and _cwd(n) == run_dir
                   and "llmw.daemon" not in _argv(n) for n, group, session, tty in _members(pid))

    @classmethod
    def start_blocker(cls) -> str | None:
        """Why no server may be started now, as one line; None when nothing is in the way.
        Reads only, so `use --preempt` asks before it stops or ends anything."""
        try:
            lock = lock_file(RUN_DIR / START_LOCK, wait=False)
        except OSError as exc:
            return "no server started: " + _lock_line(RUN_DIR / START_LOCK, exc)
        if lock:
            lock.close()
        live, unknown = cls.server_state()
        existing = cls._read_active()
        problems = [f"{path} {why}" for path, why in unknown]
        problems += [f"llmw server pid={pid} runs but is not the recorded one"
                     for pid in live if not existing or pid != existing.pid]
        if problems:
            return "no server started: " + "; ".join(problems) + ". To clear it, run: llmw stop"
        if existing and existing.pid in live and not cls._proven(existing.pid):
            return (f"no server started: pid {existing.pid} in {ACTIVE_FILE} runs and is not proven to "
                    "be an llmw server, so it was not ended; run: llmw stop")
        return None

    @classmethod
    def clear_dead_state(cls) -> str | None:
        """Remove active.json and serve.pid once it is proven that no llmw server lives.

        None when nothing is left to do; else one line: why not, and the commands."""
        paths = [p for p in (ACTIVE_FILE, SERVE_PID_FILE) if os.path.lexists(p)]
        if not paths:
            return None
        try:
            lock = lock_file(RUN_DIR / START_LOCK, wait=False)
        except OSError as exc:
            return "not cleared: " + _lock_line(RUN_DIR / START_LOCK, exc) + "; llmw stop"
        if lock is None:
            return "not cleared: an llmw server start is running; once it has ended, run: llmw stop"
        with lock:
            live, unknown = cls.server_state()
            files = " ".join(shlex.quote(str(p)) for p in paths)
            if live:  # each leads its own process group
                names = ", ".join(f"pid={pid} {name}" for pid, name in live.items())
                ours = [pid for pid in live if cls._proven(pid)]
                if len(ours) < len(live):
                    other = " ".join(str(pid) for pid in live if pid not in ours)
                    # ps shows nothing for a thread's number, so name the program it belongs to
                    shown = ",".join(str(_program(pid)) for pid in live if pid not in ours)
                    return (f"not cleared ({names}): pid {other} is not proven to be an llmw server, so it "
                            f"was not ended; check with: ps -fp {shown}; if it is no "
                            f"model server, run: rm -r {files}")
                kill = "kill -9 -- " + " ".join(f"-{pid}" for pid in ours)
                return f"not cleared, an llmw server still runs ({names}); run: {kill}; llmw stop"
            if unknown:
                found = cls._run_dir_processes()
                if found is None:
                    return ("not cleared: the processes cannot be listed; once no llmw model server runs, "
                            f"run: rm -r {files}")
                if found:
                    names = ", ".join(f"pid={pid} {name}" for pid, name in found.items())
                    ours = [str(pid) for pid in found if cls._proven(pid)]
                    do = f"run: kill {' '.join(ours)}; llmw stop" if ours else "end it, then run: llmw stop"
                    return f"not cleared, a model server may run ({names}); {do}"
            for path in paths:
                try:
                    path.unlink(missing_ok=True)
                except OSError as exc:
                    return (f"not cleared: {path} cannot be removed ({type(exc).__name__}); "
                            f"run: rm -r {shlex.quote(str(path))}; llmw stop")
        return None

    @staticmethod
    def _run_dir_processes() -> dict[int, str] | None:
        """{pid: name} of what runs in the run folder, where llmw starts its servers; None when unknown.

        Not counted: this process and its parents, and the llmw daemon."""
        from llmw.config import PID_FILE
        try:
            entries = os.listdir("/proc")
        except OSError:
            return None
        skip, pid = set(), os.getpid()
        while pid > 1 and pid not in skip:
            skip.add(pid)
            try:
                with open(f"/proc/{pid}/stat", "rb") as f:
                    pid = int(f.read().rsplit(b")", 1)[1].split()[1])
            except (OSError, IndexError, ValueError):
                break
        try:
            skip.add(int(PID_FILE.read_text().strip()))
        except (OSError, ValueError):
            pass
        run_dir, found = os.path.realpath(RUN_DIR), {}
        for entry in entries:
            if not entry.isdigit() or int(entry) in skip:
                continue
            try:
                if os.readlink(f"/proc/{entry}/cwd") != run_dir:
                    continue
                with open(f"/proc/{entry}/stat", "rb") as f:
                    head, tail = f.read().rsplit(b")", 1)
            except (OSError, ValueError):  # ended meanwhile, or not ours to look at
                continue
            if tail.split()[0] != b"Z":
                found[int(entry)] = head.split(b"(", 1)[1].decode(errors="replace")
        return found

    @classmethod
    def _server_alive(cls, pid: int) -> bool:
        """The server or anything in the process group it leads (its workers) still runs."""
        if cls._pid_alive(pid):
            return True
        try:
            entries = os.listdir("/proc")
        except OSError:
            return False
        for entry in entries:
            if not entry.isdigit():
                continue
            try:
                with open(f"/proc/{entry}/stat", "rb") as f:
                    fields = f.read().rsplit(b")", 1)[1].split()  # state ppid pgrp
            except (OSError, IndexError):
                continue
            if len(fields) > 2 and fields[0] != b"Z" and int(fields[2]) == pid:
                return True
        return False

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
        with self._lock, _start_lock():
            existing = self._read_active()
            alive = bool(existing) and self._recorded_alive(existing.pid)
            if alive and not replace:
                raise RuntimeError(f"{existing.engine} already serving {existing.repo} (pid {existing.pid})")
            blocker = self.start_blocker()
            if blocker:
                raise ServerStateUnknown(blocker)
            if alive and not self._stop_locked(existing):
                raise RuntimeError(f"the running server (pid {existing.pid}) did not end; no server started")
            actual_port = port or _extract_port(args) or SERVE_PORT
            log_path = LOG_DIR / f"{self.engine}-{int(time.time())}.log"
            env = build_subprocess_env(extra=env_extra or None)
            cmd = self.build_command(args, binary=binary)
            self._write_active(None)  # a stale one must not let `stop` clear the mark below
            proc = None
            try:
                with open_private(log_path) as log:
                    # From here on serve.pid says "a server may live", whatever ends this command.
                    SERVE_PID_FILE.write_text(_mark(), encoding="utf-8")
                    proc = subprocess.Popen(
                        cmd,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        env=env,
                        start_new_session=True,
                        cwd=str(RUN_DIR),
                    )
                SERVE_PID_FILE.write_text(_record(proc.pid), encoding="utf-8")
                state = ActiveState(
                    repo=repo, pid=proc.pid, port=actual_port, engine=self.engine,
                    log_path=str(log_path), started_at=time.time(), args=list(args),
                )
                self._write_active(state)
                return state
            except BaseException as exc:  # Ctrl-C, SIGTERM, SIGHUP too
                if proc is not None:
                    self._end_new(proc)
                elif isinstance(exc, Exception):  # Popen itself failed: nothing was started
                    SERVE_PID_FILE.unlink(missing_ok=True)
                raise

    def _end_new(self, proc: subprocess.Popen) -> None:
        """Stop the server start() has just spawned. Its files go only once it is proven gone."""
        if self._end_group(proc.pid, 30.0):
            proc.poll()  # reap it
            self._write_active(None)
            SERVE_PID_FILE.unlink(missing_ok=True)

    def _end_group(self, pid: int, timeout: float) -> bool:
        """SIGTERM, then SIGKILL, the server's process group. True once nothing of it runs."""
        try:
            group = os.getpgid(pid)
        except ProcessLookupError:
            group = pid  # the server is gone, its workers are not
        for sig, wait in ((signal.SIGTERM, timeout), (signal.SIGKILL, KILL_WAIT_S)):
            try:
                os.killpg(group, sig)
            except ProcessLookupError:
                pass
            except PermissionError:
                return False
            deadline = time.time() + wait
            while self._server_alive(pid):
                if time.time() >= deadline:
                    break
                time.sleep(0.1)
            else:
                return True
        return False

    def stop(self, timeout: float = 30.0) -> bool:
        with self._lock:
            state = self._read_active()
            if state is None:
                return False
            return self._stop_locked(state, timeout=timeout)

    def _stop_locked(self, state: ActiveState, timeout: float = 30.0) -> bool:
        """False, with the state kept, when the server could not be ended."""
        if self._recorded_alive(state.pid) and not (
                self._proven(state.pid) and self._end_group(state.pid, timeout)):
            return False
        try:  # a file that cannot be removed stays; clear_dead_state says so
            self._write_active(None)
            # a serve.pid that names something else, or nothing, stays: it is not proven gone
            if _parse_record(SERVE_PID_FILE.read_text("utf-8"))[0] == state.pid:
                SERVE_PID_FILE.unlink()
        except (OSError, ValueError):
            pass
        return True

    # -------- status / health --------
    def status(self) -> dict[str, Any]:
        state = self._read_active()
        if state is None:
            return {"running": False, "engine": self.engine}
        alive = self._pid_alive(state.pid) and self._recorded_alive(state.pid)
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