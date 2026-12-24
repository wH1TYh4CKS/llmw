"""The desktop starts only when it is proven that no card is held and no llmw server lives.

Every call that would touch the system is replaced; the "server" is a sleeping stand-in process.
"""
from __future__ import annotations

import os
import signal

import pytest

from llmw import preempt, recover
from llmw import cli
from llmw.backends import base
from llmw.backends.vllm import VllmBackend
from tests.test_desktop import signals, stack, system  # noqa: F401  (fixtures)


@pytest.fixture
def spawned(monkeypatch, stack):
    """The server processes llmw started. Whatever a test leaves alive is killed."""
    procs = []
    real = base.subprocess.Popen

    def popen(*a, **kw):
        procs.append(real(*a, **kw))
        return procs[-1]

    monkeypatch.setattr(base.subprocess, "Popen", popen)
    yield procs
    for p in procs:
        if p.poll() is None:
            p.kill()
            p.wait()


def inject(monkeypatch, event):
    if isinstance(event, int):
        os.kill(os.getpid(), event)
        pytest.fail("the signal was not taken")
    raise event


def at_popen_return(monkeypatch, event):
    real = base.subprocess.Popen

    def popen(*a, **kw):
        real(*a, **kw)
        inject(monkeypatch, event)

    monkeypatch.setattr(base.subprocess, "Popen", popen)


def at_pid_write(monkeypatch, event):
    real = type(base.SERVE_PID_FILE).write_text

    def write_text(self, data, *a, **kw):
        if self == base.SERVE_PID_FILE and not data.startswith("starting"):
            inject(monkeypatch, event)
        return real(self, data, *a, **kw)

    monkeypatch.setattr(type(base.SERVE_PID_FILE), "write_text", write_text)


def at_state_object(monkeypatch, event):
    monkeypatch.setattr(base, "ActiveState", lambda *a, **kw: inject(monkeypatch, event))


def at_write_active(monkeypatch, event):
    real = base.SubprocessBackend._write_active

    def write(self, state):
        if state is None:
            return real(self, state)
        inject(monkeypatch, event)

    monkeypatch.setattr(base.SubprocessBackend, "_write_active", write)


def after_write_active(monkeypatch, event):
    real = base.SubprocessBackend._write_active

    def write(self, state):
        real(self, state)
        if state is not None:
            inject(monkeypatch, event)

    monkeypatch.setattr(base.SubprocessBackend, "_write_active", write)


POINTS = [at_popen_return, at_pid_write, at_state_object, at_write_active, after_write_active]
EVENTS = [OSError(28, "disk full"), KeyboardInterrupt(), signal.SIGTERM, signal.SIGHUP]


@pytest.mark.parametrize("event", EVENTS, ids=["error", "ctrl-c", "sigterm", "sighup"])
@pytest.mark.parametrize("point", POINTS, ids=lambda f: f.__name__)
def test_an_event_during_start_never_leaves_a_server_under_the_desktop(
        monkeypatch, capsys, stack, system, signals, spawned, point, event):
    if point is at_popen_return and isinstance(event, OSError):
        pytest.skip("an error there is Popen failing, which starts nothing")
    repo = stack.vllm_model()
    point(monkeypatch, event)
    with pytest.raises(BaseException):
        cli.main(["use", repo, "--preempt", "--no-wait"])
    assert len(spawned) == 1
    gone = spawned[0].poll() is not None
    # At Popen's own return llmw never gets the process: it cannot stop it, so the desktop stays off.
    assert gone is (point is not at_popen_return)
    assert ("start" in system.asked) is gone
    if not gone:
        assert preempt.PREEMPT_STATE_PATH.is_file()
        assert "serve.pid names no server" in capsys.readouterr().err.replace(str(stack.run) + "/", "")


def test_a_server_that_cannot_be_stopped_keeps_the_desktop_off(monkeypatch, capsys, stack, system, spawned):
    repo = stack.vllm_model()
    at_write_active(monkeypatch, OSError(28, "disk full"))
    monkeypatch.setattr(base.SubprocessBackend, "_end_group", lambda *a: False)
    with pytest.raises(OSError):
        cli.main(["use", repo, "--preempt"])
    assert "start" not in system.asked and spawned[0].poll() is None
    assert f"llmw server pid={spawned[0].pid}" in capsys.readouterr().err


def test_a_program_that_cannot_be_started_gives_the_desktop_back(monkeypatch, stack, system):
    repo = stack.vllm_model()

    def no_program(*a, **kw):
        raise FileNotFoundError("no such program")

    monkeypatch.setattr(base.subprocess, "Popen", no_program)
    with pytest.raises(FileNotFoundError):
        cli.main(["use", repo, "--preempt"])
    assert system.asked[-1] == "start" and not (stack.run / "serve.pid").exists()


@pytest.mark.parametrize("name, text", [
    ("active.json", "{ broken"), ("active.json", "[1]"), ("active.json", '{"pid": "7"}'),
    ("active.json", b"\xff\xfe"), ("active.json", None), ("serve.pid", "starting"), ("serve.pid", ""),
    ("serve.pid", "0"),
])
def test_an_unreadable_server_state_keeps_the_desktop_off(capsys, stack, system, name, text):
    system.cards, system.desktop = [], False
    preempt.PREEMPT_STATE_PATH.write_text('{"stopped_units": ["display-manager.service"]}')
    path = stack.run / name
    if text is None:
        path.mkdir()
    else:
        path.write_bytes(text if isinstance(text, bytes) else text.encode())
    assert cli.main(["stop", "--restore"]) == 1
    assert system.asked == [] and preempt.PREEMPT_STATE_PATH.is_file()
    assert f"unknown: {path} " in capsys.readouterr().err


def test_serve_pid_alone_keeps_the_desktop_off(capsys, stack, system, spawned):
    system.cards, system.desktop = [], False
    preempt.PREEMPT_STATE_PATH.write_text('{"stopped_units": ["display-manager.service"]}')
    proc = base.subprocess.Popen(["x"], start_new_session=True, cwd=stack.run)
    (stack.run / "serve.pid").write_text(str(proc.pid))
    assert cli.main(["stop", "--restore"]) == 1
    assert system.asked == [] and f"kill {proc.pid}" in capsys.readouterr().err


@pytest.mark.parametrize("name, text", [("active.json", "{ broken"), ("serve.pid", "starting")])
def test_no_server_is_started_over_an_unknown_one(capsys, stack, system, spawned, name, text):
    repo = stack.vllm_model()
    (stack.run / name).write_text(text)
    assert cli.main(["use", repo, "--preempt"]) == 1
    err = capsys.readouterr().err
    assert spawned == [] and "start" not in system.asked and "no server started" in err
    assert (stack.run / name).read_text() == text


def test_daemon_start_keeps_the_state_of_a_server_it_cannot_end(monkeypatch, stack, spawned):
    proc = base.subprocess.Popen(["x"], start_new_session=True)
    stack.active_file.write_text(
        '{"repo": "o/m", "pid": %d, "port": %d, "log_path": "l", "started_at": 0, "args": []}'
        % (proc.pid, stack.port))
    monkeypatch.setattr(base.SubprocessBackend, "_end_group", lambda *a: False)
    assert recover.reconcile_on_startup(base.SubprocessBackend())["action"] == "kept"
    assert stack.active_file.is_file()


@pytest.mark.parametrize("line", [
    "[Insufficient Permissions], [N/A], [N/A], GPU-x", "garbage", "0, x, 1, GPU-x"])
def test_a_line_nvidia_smi_cannot_fill_means_unknown(monkeypatch, line):
    monkeypatch.setattr(preempt.shutil, "which", lambda name: "/made-up/" + name)
    out = "4242, prog, 100, GPU-x\n" + line + "\n"
    monkeypatch.setattr(preempt.subprocess, "run",
                        lambda *a, **kw: type("R", (), {"returncode": 0, "stdout": out})())
    assert preempt._query_gpu_pids() is None
    assert [p["pid"] for p in preempt._gpu_compute_pids()] == [4242]


def every_line_after_popen(monkeypatch, stack, spawned, act):
    """Run start() and call act() once, at the n-th line that runs with the server spawned."""
    import sys
    codes = {base.SubprocessBackend.start.__code__, base.SubprocessBackend._write_active.__code__}
    seen: list[str] = []
    target = [0]

    def local(frame, event, arg):
        if event == "line" and spawned:
            seen.append(f"{frame.f_code.co_name}:{frame.f_lineno}")
            if len(seen) == target[0]:
                act()
        return local

    def run(n, backend):
        seen.clear()
        target[0] = n
        old = sys.gettrace()
        sys.settrace(lambda frame, event, arg: local if frame.f_code in codes else None)
        try:
            backend.start("org/m", ["--model", "x"])
        finally:
            sys.settrace(old)
        return seen

    return run


@pytest.mark.parametrize("event", EVENTS, ids=["error", "ctrl-c", "sigterm", "sighup"])
def test_every_line_between_popen_and_the_end_of_start(monkeypatch, capsys, stack, system, signals, spawned, event):
    system.cards = []
    run = every_line_after_popen(monkeypatch, stack, spawned, lambda: inject(monkeypatch, event))
    backend = VllmBackend()
    lines = list(run(0, backend))
    backend.stop()
    assert lines
    results = []
    for n, line in enumerate(lines, 1):
        spawned.clear()
        preempt.PREEMPT_STATE_PATH.write_text('{"stopped_units": ["display-manager.service"]}')
        system.asked.clear()
        desktop = cli._Desktop(due=True)
        backend = VllmBackend()  # an event on the lock's own line leaves the old lock taken
        with pytest.raises(BaseException):
            with cli._signals_interrupt(desktop):
                run(n, backend)
        stopped = spawned[0].poll() is not None
        preempt.restore(verbose=False)
        started = "start" in system.asked
        print(f"{line}: server {'stopped' if stopped else 'RUNS'}, desktop {'started' if started else 'off'}")
        assert started is stopped, line  # stopped and given back, or left running with the desktop off
        results.append(stopped)
        if not stopped:
            spawned[0].kill()
            spawned[0].wait()
            VllmBackend().stop()
        spawned.clear()
    assert results == [True] * (len(lines) - 1) + [False]  # the last line releases the lock


@pytest.mark.parametrize("data", [
    b"{", b"", b"[1]", b"5", b"{}", b'{"stopped_units": 5}', b'{"stopped_units": "gdm"}',
    b'{"stopped_units": [1]}', b"\xff\xfe",
])
def test_a_damaged_preempt_state_is_one_plain_line(capsys, stack, system, data):
    system.cards, system.desktop = [], False
    preempt.PREEMPT_STATE_PATH.write_bytes(data)
    assert cli.main(["stop", "--restore"]) == 1
    err = capsys.readouterr().err
    assert err.count("\n") == 1 and "is damaged or cannot be read" in err
    assert system.asked == [] and preempt.PREEMPT_STATE_PATH.read_bytes() == data
    assert preempt._saved_units() == []


def test_the_kill_line_leaves_out_init_and_llmw(monkeypatch, capsys, stack, system):
    from llmw import config
    monkeypatch.setattr(config, "PID_FILE", stack.run / "daemon.pid")
    (stack.run / "daemon.pid").write_text("999999998")
    system.cards = [{"pid": p, "name": "n", "vram_mb": 1.0} for p in (1, os.getpid(), 999999998, 999999999)]
    system.desktop = False
    preempt.PREEMPT_STATE_PATH.write_text('{"stopped_units": ["display-manager.service"]}')
    assert cli.main(["stop", "--restore"]) == 1
    err = capsys.readouterr().err
    assert "pid=999999999 " in err and "kill" not in err and "pid=1 " in err and system.asked == []
