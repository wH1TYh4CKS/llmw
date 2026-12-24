"""The desktop is never started while a program holds an NVIDIA card.

Every call that would touch the system is replaced; no desktop, process or card is used.
"""
from __future__ import annotations

import os
import signal

import pytest

from llmw import autoconfig, cli, preempt
from llmw.backends import base
from tests._stack import Stack

OTHER = {"pid": 999999999, "name": "made-up-server", "vram_mb": 100.0}


@pytest.fixture
def stack(monkeypatch, tmp_path):
    stack = Stack(monkeypatch, tmp_path)
    yield stack
    stack.stop()


@pytest.fixture
def system(monkeypatch, tmp_path):
    """A made-up desktop and made-up card programs: what was asked of them, and what holds the cards."""
    class System:
        asked: list[str] = []
        cards: list | None = [dict(OTHER)]
        desktop = True

    s = System()
    s.asked = []

    def no_real_call(*a, **kw):
        raise AssertionError(f"a real system call: {a}")

    def unit(verb, name):
        s.asked.append(verb)
        s.desktop = verb == "start"
        return 0, ""

    def end(pid, *a):
        s.asked.append("kill")
        s.cards = [p for p in s.cards if p["pid"] != pid]
        return True

    monkeypatch.setattr(preempt.subprocess, "run", no_real_call)
    monkeypatch.setattr(preempt, "PREEMPT_STATE_PATH", tmp_path / "preempt-state.json")
    monkeypatch.setattr(preempt, "_systemctl",
                        lambda *a: (0 if s.desktop and a[-1] == "display-manager.service" else 3, ""))
    monkeypatch.setattr(preempt, "_systemctl_with_sudo", unit)
    monkeypatch.setattr(preempt, "_gpu_compute_pids", lambda: list(s.cards or []))
    monkeypatch.setattr(preempt, "_query_gpu_pids", lambda: s.cards, raising=False)
    monkeypatch.setattr(preempt, "RESTORE_WAIT_S", 0.0, raising=False)
    monkeypatch.setattr(preempt, "_kill_pid", end)
    monkeypatch.setattr(preempt, "_wait_gpus_clear", lambda *a, **kw: True)
    return s


def fail(error):
    def raiser(*a, **kw):
        raise error
    return raiser


@pytest.fixture
def server(stack):
    """Another llmw server: a sleeping process in its own group stands for it."""
    here = os.getcwd()
    os.chdir(stack.run)  # llmw starts its servers in data/run
    try:
        pid = os.posix_spawn("/bin/sleep", ["sleep", "60"], os.environ, setsid=True)
    finally:
        os.chdir(here)
    stack.active_file.write_text(
        '{"repo": "org/other", "pid": %d, "port": 1, "log_path": "l", "started_at": 0, "args": []}' % pid)
    yield pid
    os.kill(pid, signal.SIGKILL)
    os.waitpid(pid, 0)


@pytest.mark.parametrize("error", [RuntimeError("boom"), KeyboardInterrupt()], ids=["error", "ctrl-c"])
def test_failure_with_another_server_running_leaves_the_desktop_off(monkeypatch, capsys, stack, system, server, error):
    repo = stack.vllm_model()
    monkeypatch.setattr(autoconfig, "plan", fail(error))
    with pytest.raises(type(error)):
        cli.main(["use", repo, "--preempt"])
    err = capsys.readouterr().err
    assert "start" not in system.asked
    assert "the desktop is NOT started" in err and f"llmw server pid={server} repo=org/other" in err
    assert "  llmw stop\n" in err and "llmw stop --restore\n" in err
    assert preempt.PREEMPT_STATE_PATH.is_file()


@pytest.mark.parametrize("cards", [[OTHER], None], ids=["a program", "cannot tell"])
def test_restore_starts_nothing_while_the_cards_are_not_known_free(capsys, stack, system, cards):
    system.cards, system.desktop = cards, False
    preempt.PREEMPT_STATE_PATH.write_text('{"stopped_units": ["display-manager.service"]}')
    assert cli.main(["stop", "--restore"]) == 1
    err = capsys.readouterr().err
    assert system.asked == [] and preempt.PREEMPT_STATE_PATH.is_file()
    assert ("pid=999999999" if cards else "nvidia-smi did not answer") in err and "llmw stop --restore" in err
    assert "kill" not in err


def test_restore_starts_the_desktop_once_the_cards_are_free(capsys, stack, system):
    system.cards, system.desktop = [], False
    preempt.PREEMPT_STATE_PATH.write_text('{"stopped_units": ["display-manager.service"]}')
    assert cli.main(["stop", "--restore"]) == 0
    assert system.asked == ["start"] and not preempt.PREEMPT_STATE_PATH.exists()


def test_a_second_preempt_keeps_what_the_first_one_stopped(monkeypatch, capsys, stack, system, server):
    repo = stack.vllm_model()
    monkeypatch.setattr(autoconfig, "plan", fail(RuntimeError("boom")))
    for _ in range(2):
        with pytest.raises(RuntimeError):
            cli.main(["use", repo, "--preempt"])
    stack.active_file.unlink()
    assert cli.main(["stop", "--restore"]) == 0
    assert system.asked[-1] == "start"


@pytest.mark.parametrize("answer", [(9, "error text"), (0, "")], ids=["nvidia-smi fails", "no programs"])
def test_a_failing_nvidia_smi_is_not_an_empty_card(monkeypatch, answer):
    code, out = answer
    monkeypatch.setattr(preempt.shutil, "which", lambda name: "/made-up/" + name)
    monkeypatch.setattr(preempt.subprocess, "run",
                        lambda *a, **kw: type("R", (), {"returncode": code, "stdout": out})())
    assert preempt._query_gpu_pids() == (None if code else [])


@pytest.fixture
def signals():
    """A handler of the test's own, so that a signal nobody takes does not end the test run."""
    unhandled: list[int] = []
    old = {sig: signal.signal(sig, lambda n, f: unhandled.append(n)) for sig in (signal.SIGTERM, signal.SIGHUP)}
    yield unhandled
    for sig, handler in old.items():
        signal.signal(sig, handler)


@pytest.mark.parametrize("point", ["preempt", "plan", "loading"])
@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGHUP], ids=["sigterm", "sighup"])
def test_a_signal_after_preempt_gives_the_desktop_back(monkeypatch, capsys, stack, system, signals, sig, point):
    repo = stack.vllm_model()
    state = base.ActiveState(repo="r", pid=1, port=1, engine="vllm", log_path="l", started_at=0.0, args=[])
    monkeypatch.setattr(base.SubprocessBackend, "start", lambda *a, **kw: state)
    monkeypatch.setattr(base.SubprocessBackend, "stop", lambda *a, **kw: system.asked.append("server stopped"))
    monkeypatch.setattr(base.SubprocessBackend, "wait_healthy", lambda *a, **kw: True)
    owner, name = {"preempt": (preempt, "_wait_gpus_clear"), "plan": (autoconfig, "plan"),
                   "loading": (base.SubprocessBackend, "wait_healthy")}[point]
    monkeypatch.setattr(owner, name, lambda *a, **kw: os.kill(os.getpid(), sig) or pytest.fail("went on"))
    before = signal.getsignal(sig)
    with pytest.raises(SystemExit) as end:
        cli.main(["use", repo, "--preempt"])
    assert end.value.code == 128 + sig
    stopped = ["server stopped"] if point == "loading" else []
    assert system.asked == ["stop", "kill", *stopped, "start"]
    assert signals == [] and signal.getsignal(sig) == before


def test_a_second_signal_does_not_cut_the_give_back_short(monkeypatch, capsys, stack, system, signals):
    repo = stack.vllm_model()
    real = preempt.restore

    def restore(**kw):
        os.kill(os.getpid(), signal.SIGTERM)
        return real(**kw)

    monkeypatch.setattr(preempt, "restore", restore)
    monkeypatch.setattr(autoconfig, "plan", lambda *a, **kw: os.kill(os.getpid(), signal.SIGHUP))
    with pytest.raises(SystemExit):
        cli.main(["use", repo, "--preempt"])
    assert system.asked == ["stop", "kill", "start"]


def test_a_signal_with_another_server_running_leaves_the_desktop_off(monkeypatch, capsys, stack, system, server,
                                                                    signals):
    repo = stack.vllm_model()
    monkeypatch.setattr(autoconfig, "plan", lambda *a, **kw: os.kill(os.getpid(), signal.SIGHUP))
    with pytest.raises(SystemExit):
        cli.main(["use", repo, "--preempt"])
    assert "start" not in system.asked and "the desktop is NOT started" in capsys.readouterr().err
