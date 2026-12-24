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
                                   "active.json too"])
def test_a_stale_serve_pid_does_not_block_use(capsys, stack, system, sleeper, stale):
    system.cards = []
    repo = stack.vllm_model()
    pid = sleeper()  # another process has the old number now
    text = {"other boot": f"{pid} {OTHER_BOOT} {start_time(pid)}",
            "other start time": f"{pid} {boot_id()} {int(start_time(pid)) - 1}",
            "mark of an earlier boot": f"starting {OTHER_BOOT}",
            "active.json too": f"{pid} {OTHER_BOOT} {start_time(pid)}"}[stale]
    (stack.run / "serve.pid").write_text(text)
    if stale == "active.json too":
        stack.active_file.write_text(active(pid))
    assert cli.main(["use", repo, "--no-wait"]) == 0, capsys.readouterr().err
    assert alive(pid) and len(stack.started) == 1


def test_an_unreadable_active_json_is_not_cancelled_by_an_old_serve_pid(capsys, stack, system, sleeper):
    system.cards = []
    repo = stack.vllm_model()
    pid = sleeper()
    (stack.run / "serve.pid").write_text(f"{pid} {OTHER_BOOT} {start_time(pid)}")
    stack.active_file.write_text("")
    assert cli.main(["use", repo, "--no-wait"]) == 1
    assert "active.json names no server" in capsys.readouterr().err.replace(str(stack.run) + "/", "")
    assert alive(pid) and stack.started == []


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


# -- 2. llmw stop clears what is proven dead --

@pytest.mark.parametrize("files", [
    {"active.json": "{ broken"}, {"serve.pid": "starting"}, {"serve.pid": ""},
    {"active.json": "[1]", "serve.pid": "garbage"}, {"active.json": "{ broken", "serve.pid": "999999999"},
], ids=["active", "mark", "empty", "both", "dead number"])
def test_stop_clears_unreadable_files_when_nothing_lives(capsys, stack, system, files):
    owe_desktop(system)
    for name, text in files.items():
        (stack.run / name).write_text(text)
    assert cli.main(["stop"]) == 0, capsys.readouterr().err
    assert not stack.active_file.exists() and not (stack.run / "serve.pid").exists()
    assert system.asked == [] and cli.main(["stop", "--restore"]) == 0
    assert system.asked == ["start"]


@pytest.mark.parametrize("name, text", [("serve.pid", "starting"), ("active.json", "{ broken")])
def test_stop_keeps_the_files_while_a_server_may_live(capsys, stack, system, sleeper, name, text):
    owe_desktop(system)
    pid = sleeper(cwd=stack.run)  # a server llmw started and never recorded
    (stack.run / name).write_text(text)
    assert cli.main(["stop"]) == 1
    out = capsys.readouterr()
    assert out.err.count("\n") == 1 and f"kill {pid}; llmw stop" in out.err and "nothing running" not in out.out
    assert (stack.run / name).read_text() == text and alive(pid)


def test_stop_names_a_server_that_only_serve_pid_knows(capsys, stack, system, sleeper):
    pid = sleeper(cwd=stack.run)
    (stack.run / "serve.pid").write_text(str(pid))
    assert cli.main(["stop"]) == 1
    err = capsys.readouterr().err
    assert err.count("\n") == 1 and f"kill -9 -- -{pid}; llmw stop" in err
    assert (stack.run / "serve.pid").exists() and alive(pid)


def test_stop_prints_the_command_for_a_file_it_cannot_remove(capsys, stack, system):
    stack.active_file.mkdir()
    assert cli.main(["stop"]) == 1
    err = capsys.readouterr().err
    assert err.count("\n") == 1 and f"rm -r {stack.active_file}; llmw stop" in err


def test_stop_clears_nothing_while_a_start_is_running(capsys, stack, system):
    (stack.run / "serve.pid").write_text("starting")
    with open(stack.run / "start.lock", "a") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        assert cli.main(["stop"]) == 1
    assert "start is running" in capsys.readouterr().err
    assert (stack.run / "serve.pid").read_text() == "starting"


def test_daemon_stop_clears_and_says_what_it_cannot(stack, sleeper):
    (stack.run / "serve.pid").write_text("starting")
    assert stack.client.post("/stop", headers=stack.headers).json() == {"stopped": False}
    assert not (stack.run / "serve.pid").exists()
    pid = sleeper(cwd=stack.run)
    (stack.run / "serve.pid").write_text("starting")
    answer = stack.client.post("/stop", headers=stack.headers).json()
    assert f"kill {pid}; llmw stop" in answer["not_cleared"]


# -- 3. the daemon gives the same plain line --

def test_daemon_serve_gives_the_same_plain_line(capsys, stack, system):
    system.cards = []
    repo = stack.vllm_model()
    (stack.run / "serve.pid").write_text("starting")
    assert cli.main(["use", repo]) == 1
    line = capsys.readouterr().err.strip()
    answer = stack.serve(repo)
    assert answer.status_code == 409 and answer.json() == {"detail": line}
    assert "\n" not in line and "llmw stop" in line and stack.started == []


# -- 4. a second terminal during use --preempt --

def test_stop_restore_starts_nothing_while_use_preempt_runs(monkeypatch, capsys, stack, system):
    repo = stack.vllm_model()
    second = []
    real = autoconfig.plan

    def plan(*a, **kw):
        second.append((cli.main(["stop", "--restore"]), list(system.asked), cli.main(["use", repo, "--preempt"])))
        return real(*a, **kw)

    monkeypatch.setattr(autoconfig, "plan", plan)
    assert cli.main(["use", repo, "--preempt", "--no-wait"]) == 0
    assert second == [(1, ["stop", "kill"], 1)]
    assert "use --preempt" in capsys.readouterr().err and "start" not in system.asked


def test_the_lock_is_passed_to_the_give_back_and_ends_with_start(monkeypatch, capsys, stack, system):
    from llmw.backends import base
    repo = stack.vllm_model()

    def plan_fails(*a, **kw):
        raise RuntimeError("boom")

    with monkeypatch.context() as mp:
        mp.setattr(autoconfig, "plan", plan_fails)
        with pytest.raises(RuntimeError):
            cli.main(["use", repo, "--preempt"])
    assert system.asked[-1] == "start"  # its own give-back is not stopped by its own lock
    held = []

    def probe():
        with open(stack.run / "preempt.lock", "a") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                held.append(False)
            except BlockingIOError:
                held.append(True)

    real = base.SubprocessBackend._write_active

    def write(self, state):
        if state is not None:  # start() has spawned the server and not yet returned
            probe()
        real(self, state)

    monkeypatch.setattr(base.SubprocessBackend, "_write_active", write)
    monkeypatch.setattr(base.SubprocessBackend, "wait_healthy", lambda *a, **kw: probe() or True)
    assert cli.main(["use", repo, "--preempt"]) == 0
    assert held == [True, False]
