"""Two files that contradict each other are unknown, and unknown keeps the desktop off.

Every call that would touch the system is replaced; other processes are sleeping stand-ins.
"""
from __future__ import annotations

import os
import signal

import pytest

from llmw import cli, preempt
from llmw.backends import base
from tests.test_desktop import signals, stack, system  # noqa: F401  (fixtures)
from tests.test_desktop_rework import (  # noqa: F401
    OTHER_BOOT,
    active,
    alive,
    boot_id,
    owe_desktop,
    sleeper,
    start_time,
)

DEAD = 999999999


def record(pid, boot=None, start=None):
    return f"{pid} {boot or boot_id()} {start_time(pid) if start is None else start}"


# name -> (serve.pid of the server's number s and an unrelated program's u, it names the server)
SERVE = {
    "missing": (lambda s, u: None, False),
    "good": (lambda s, u: record(s), True),
    "bare": (lambda s, u: str(s), True),
    "dead": (lambda s, u: f"{DEAD} {boot_id()} 5", False),
    "other boot": (lambda s, u: record(s, boot=OTHER_BOOT), True),
    "short start": (lambda s, u: record(s, start=start_time(s)[:-1]), True),
    "wrong start": (lambda s, u: record(s, start=1), True),
    "damaged start": (lambda s, u: record(s, start="x"), True),
    "damaged boot": (lambda s, u: record(s, boot="x"), True),
    "mark": (lambda s, u: f"starting {boot_id()}", False),
    "mark of an earlier boot": (lambda s, u: f"starting {OTHER_BOOT}", False),
    "empty": (lambda s, u: "", False),
    "garbage": (lambda s, u: "garbage", False),
    "zero": (lambda s, u: "0", False),
    "another program": (lambda s, u: record(u), False),
    "folder": (lambda s, u: ..., False),
}
ACTIVE = {
    "missing": lambda s, u: None,
    "good": lambda s, u: active(s),
    "dead": lambda s, u: active(DEAD),
    "another program": lambda s, u: active(u),
    "broken": lambda s, u: "{ broken",
    "empty": lambda s, u: "",
    "list": lambda s, u: "[1]",
    "text number": lambda s, u: '{"pid": "7"}',
    "not utf-8": lambda s, u: b"\xff\xfe",
    "init": lambda s, u: active(1),
    "folder": lambda s, u: ...,
}


def write(path, content):
    if content is ...:
        path.mkdir()
    elif content is not None:
        path.write_bytes(content if isinstance(content, bytes) else content.encode())


@pytest.mark.parametrize("command", ["restore", "stop --restore"])
def test_the_176_states_never_start_the_desktop_over_a_named_server(
        monkeypatch, capsys, stack, system, sleeper, command):
    assert len(SERVE) * len(ACTIVE) == 176
    over, run = [], 0
    for serve_name, (serve_text, serve_names) in SERVE.items():
        for active_name, active_text in ACTIVE.items():
            server, unrelated = sleeper(cwd=stack.run), sleeper()
            for name, content in (("serve.pid", serve_text(server, unrelated)),
                                  ("active.json", active_text(server, unrelated))):
                path = stack.run / name
                if path.is_dir():
                    path.rmdir()
                else:
                    path.unlink(missing_ok=True)
                write(path, content)
            owe_desktop(system)
            system.asked.clear()
            preempt.restore(verbose=False) if command == "restore" else cli.main(["stop", "--restore"])
            capsys.readouterr()
            run += 1
            named = serve_names or active_name == "good"
            if named and "start" in system.asked and base.SubprocessBackend._pid_alive(server):
                over.append((serve_name, active_name))
    assert run == 176 and over == []


@pytest.mark.parametrize("serve", [
    lambda s: record(s, boot=OTHER_BOOT), lambda s: f"starting {OTHER_BOOT}",
    lambda s: record(s, start=start_time(s)[:-1]),
], ids=["B1 other boot", "B1 earlier mark", "B2 short start"])
def test_a_record_that_does_not_fit_cancels_no_other_file(capsys, stack, system, sleeper, serve):
    pid = sleeper(cwd=stack.run)
    owe_desktop(system)
    (stack.run / "serve.pid").write_text(serve(pid))
    stack.active_file.write_text(active(pid))
    preempt.restore(verbose=True)
    assert system.asked == [] and f"llmw server pid={pid}" in capsys.readouterr().err


def test_a_misfit_record_of_a_model_server_elsewhere_is_unknown(monkeypatch, capsys, stack, system, sleeper):
    pid = sleeper()
    owe_desktop(system)
    (stack.run / "serve.pid").write_text(record(pid, start=1))
    monkeypatch.setattr(base, "_argv", lambda n: ["/opt/llama-server", "-m", "x"])
    preempt.restore(verbose=True)
    assert system.asked == [] and "unknown:" in capsys.readouterr().err


def test_two_files_that_name_different_numbers_are_unknown(capsys, stack, system):
    owe_desktop(system)
    (stack.run / "serve.pid").write_text(str(DEAD))
    stack.active_file.write_text(active(DEAD - 1))
    preempt.restore(verbose=True)
    assert system.asked == [] and "names another server" in capsys.readouterr().err
    assert cli.main(["stop", "--restore"]) == 0 and system.asked == ["start"]


@pytest.mark.parametrize("files", ["both", "active only", "bare only"])
def test_stop_ends_and_names_no_program_that_is_not_proven(capsys, stack, system, sleeper, files):
    owe_desktop(system)
    pid = sleeper()  # nothing to do with llmw
    if files != "active only":
        (stack.run / "serve.pid").write_text(str(pid))
    if files != "bare only":
        stack.active_file.write_text(active(pid))
    cli.main(["stop", "--restore"])
    err = capsys.readouterr().err
    assert alive(pid) and "kill " not in err and f"-{pid}" not in err


@pytest.mark.parametrize("files", ["both", "bare only"])
def test_an_old_bare_number_of_another_program_does_not_block(capsys, stack, system, sleeper, files):
    system.cards = []
    repo = stack.vllm_model()
    pid = sleeper()
    (stack.run / "serve.pid").write_text(str(pid))
    if files == "both":
        stack.active_file.write_text(active(pid))
    assert cli.main(["use", repo, "--no-wait"]) == 0, capsys.readouterr().err
    assert alive(pid) and len(stack.started) == 1


def test_use_replaces_no_program_that_is_not_proven(capsys, stack, system, sleeper):
    system.cards = []
    repo = stack.vllm_model()
    pid = sleeper()
    stack.active_file.write_text(active(pid))
    assert cli.main(["use", repo]) == 1
    err = capsys.readouterr().err
    assert err.count("\n") == 1 and "not proven" in err and alive(pid) and stack.started == []


def test_a_server_of_the_older_version_is_still_ended(stack, system, sleeper):
    pid = sleeper(cwd=stack.run)
    (stack.run / "serve.pid").write_text(str(pid))
    stack.active_file.write_text(active(pid))
    assert cli.main(["stop"]) == 0 and not base.SubprocessBackend._pid_alive(pid)


@pytest.mark.parametrize("case", ["broken active.json", "mark", "unrecorded server", "program not proven"])
def test_use_preempt_touches_nothing_when_no_server_can_be_started(capsys, stack, system, sleeper, case):
    repo = stack.vllm_model()
    if case == "broken active.json":
        stack.active_file.write_text("{ broken")
    elif case == "mark":
        (stack.run / "serve.pid").write_text("starting")
    elif case == "unrecorded server":
        (stack.run / "serve.pid").write_text(str(sleeper(cwd=stack.run)))
    else:
        stack.active_file.write_text(active(sleeper()))
    assert cli.main(["use", repo, "--preempt"]) == 1
    err = capsys.readouterr().err
    assert err.count("\n") == 1 and "no server started" in err
    assert system.asked == [] and system.desktop and system.cards and stack.started == []
    assert not preempt.PREEMPT_STATE_PATH.exists()


@pytest.mark.parametrize("event", [OSError(28, "disk full"), KeyboardInterrupt(), signal.SIGTERM, signal.SIGHUP],
                         ids=["error", "ctrl-c", "sigterm", "sighup"])
def test_an_event_just_after_start_returns_still_gives_the_desktop_back(
        monkeypatch, capsys, stack, system, signals, event):
    repo = stack.vllm_model()
    real = base.SubprocessBackend.start
    pids = []

    def start(*a, **kw):
        pids.append(real(*a, **kw).pid)
        if isinstance(event, int):
            os.kill(os.getpid(), event)
        raise event

    monkeypatch.setattr(base.SubprocessBackend, "start", start)
    with pytest.raises(BaseException):
        cli.main(["use", repo, "--preempt", "--no-wait"])
    assert not base.SubprocessBackend._pid_alive(pids[0]) and system.asked[-1] == "start"
