"""A stale serve.pid does not block, `llmw stop` clears what is proven dead, the daemon says why,
and `stop --restore` waits for nobody while a `use --preempt` is on its way to a server.

Every call that would touch the system is replaced; other processes are sleeping stand-ins.
"""
from __future__ import annotations

import fcntl
import os
import signal
import subprocess

import pytest

from llmw import autoconfig, cli, preempt
from tests.test_desktop import signals, stack, system  # noqa: F401  (fixtures)

OTHER_BOOT = "00000000-0000-0000-0000-000000000000"


def boot_id():
    with open("/proc/sys/kernel/random/boot_id") as f:
        return f.read().strip()


def start_time(pid):
    with open(f"/proc/{pid}/stat", "rb") as f:
        return f.read().rsplit(b")", 1)[1].split()[19].decode()


@pytest.fixture
def sleeper():
    """Start a sleeping process in its own group, in a folder of choice."""
    procs = []

    def start(cwd="/"):
        here = os.getcwd()
        os.chdir(cwd)
        try:
            pid = os.posix_spawn("/bin/sleep", ["sleep", "60"], os.environ, setsid=True)
        finally:
            os.chdir(here)
        procs.append(pid)
        return pid

    yield start
    for pid in procs:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        os.waitpid(pid, 0)


def alive(pid):
    return os.waitpid(pid, os.WNOHANG) == (0, 0)


def active(pid, port=1):
    return '{"repo": "o/m", "pid": %d, "port": %d, "log_path": "l", "started_at": 0, "args": []}' % (pid, port)


def owe_desktop(system):
    system.cards, system.desktop = [], False
    preempt.PREEMPT_STATE_PATH.write_text('{"stopped_units": ["display-manager.service"]}')


# -- 1. a stale serve.pid does not block --

@pytest.mark.parametrize("stale", ["other boot", "other start time", "mark of an earlier boot",
                                   "active.json too", "unreadable active.json"])
def test_a_stale_serve_pid_does_not_block_use(capsys, stack, system, sleeper, stale):
    system.cards = []
    repo = stack.vllm_model()
    pid = sleeper()  # another process has the old number now
    text = {"other boot": f"{pid} {OTHER_BOOT} {start_time(pid)}",
            "other start time": f"{pid} {boot_id()} {int(start_time(pid)) - 1}",
            "mark of an earlier boot": f"starting {OTHER_BOOT}",
            "active.json too": f"{pid} {OTHER_BOOT} {start_time(pid)}",
            "unreadable active.json": f"{pid} {OTHER_BOOT} {start_time(pid)}"}[stale]
    (stack.run / "serve.pid").write_text(text)
    if stale == "active.json too":
        stack.active_file.write_text(active(pid))
    if stale == "unreadable active.json":
        stack.active_file.write_text("")
    assert cli.main(["use", repo, "--no-wait"]) == 0, capsys.readouterr().err
    assert alive(pid) and len(stack.started) == 1


def test_a_record_that_matches_the_running_process_still_counts(capsys, stack, system, sleeper):
    owe_desktop(system)
    pid = sleeper()
    (stack.run / "serve.pid").write_text(f"{pid} {boot_id()} {start_time(pid)}")
    assert cli.main(["stop", "--restore"]) == 1
    assert system.asked == [] and f"kill {pid}" in capsys.readouterr().err


def test_serve_pid_holds_the_boot_and_the_start_time(stack, system):
    system.cards = []
    assert cli.main(["use", stack.vllm_model(), "--no-wait"]) == 0
    pid, boot, start = (stack.run / "serve.pid").read_text().split()
    assert boot == boot_id() and start == start_time(int(pid))
    assert int(pid) in preempt._exclude_self_pids()
    assert cli.main(["stop"]) == 0
    assert not (stack.run / "serve.pid").exists()


def test_the_mark_holds_the_boot(monkeypatch, stack, system):
    system.cards = []
    repo = stack.vllm_model()
    seen = []

    def popen(*a, **kw):
        seen.append((stack.run / "serve.pid").read_text())
        raise FileNotFoundError("no such program")

    monkeypatch.setattr(subprocess, "Popen", popen)
    with pytest.raises(FileNotFoundError):
        cli.main(["use", repo])
    assert seen == [f"starting {boot_id()}"]
