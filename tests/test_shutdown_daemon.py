"""`shutdown_daemon()` in both deployments it actually meets.

A pidfile-only test passes green while `Shift+Q` silently fails against the
daemon that is really deployed: the systemd unit runs `-m llmw.daemon` and
never writes PID_FILE, so the pidfile branch reports "no daemon" for a daemon
that is very much alive. Both cases are covered here.

No subprocess is forked and no daemon is contacted: PID_FILE is redirected to
tmp_path, `os.kill` is faked, and `AdminClient.is_up` is monkeypatched.
"""
from __future__ import annotations

import pytest

from llmw import cli


@pytest.fixture
def pid_file(tmp_path, monkeypatch):
    path = tmp_path / "daemon.pid"
    monkeypatch.setattr(cli, "PID_FILE", path)
    return path


@pytest.fixture
def port_dead(monkeypatch):
    monkeypatch.setattr(cli.AdminClient, "is_up", lambda self: False)


@pytest.fixture
def port_alive(monkeypatch):
    monkeypatch.setattr(cli.AdminClient, "is_up", lambda self: True)


def fake_kill(alive_pids: set[int], on_term=None):
    """Stand-in for os.kill: signal 0 probes liveness, SIGTERM runs `on_term`."""

    def _kill(pid: int, sig: int) -> None:
        if sig == 0:
            if pid not in alive_pids:
                raise ProcessLookupError(pid)
            return
        if on_term is not None:
            on_term(pid, alive_pids)

    return _kill


def test_stops_a_live_pidfile_daemon(pid_file, port_dead, monkeypatch):
    pid_file.write_text("4242")
    alive = {4242}
    monkeypatch.setattr(cli.os, "kill", fake_kill(alive, on_term=lambda pid, s: s.discard(pid)))

    outcome = cli.shutdown_daemon()

    assert outcome["result"] == "stopped"
    assert outcome["pid"] == 4242
    assert not pid_file.exists()


def test_reports_stop_failed_when_the_pid_survives(pid_file, port_dead, monkeypatch):
    pid_file.write_text("4242")
    monkeypatch.setattr(cli.os, "kill", fake_kill({4242}))  # SIGTERM does nothing
    monkeypatch.setattr(cli.time, "sleep", lambda _s: None)
    ticks = iter([0.0, 11.0, 12.0, 13.0])
    monkeypatch.setattr(cli.time, "time", lambda: next(ticks))

    outcome = cli.shutdown_daemon()

    assert outcome["result"] == "stop_failed"
    assert outcome["pid"] == 4242
    # The pidfile must survive: the daemon is still holding it.
    assert pid_file.exists()


def test_unit_managed_daemon_is_refused_with_instructions(pid_file, port_alive):
    # The unit never writes a pidfile, so the port is the only evidence.
    assert not pid_file.exists()

    outcome = cli.shutdown_daemon()

    assert outcome["result"] == "unit_managed"
    assert outcome["pid"] is None
    assert "llmw service" in outcome["message"] or "systemctl" in outcome["message"]


def test_stale_pidfile_with_dead_port_reports_not_running(pid_file, port_dead, monkeypatch):
    pid_file.write_text("999999")
    monkeypatch.setattr(cli.os, "kill", fake_kill(set()))

    outcome = cli.shutdown_daemon()

    assert outcome["result"] == "not_running"
    assert not pid_file.exists()


def test_stale_pidfile_with_live_port_is_treated_as_unit_managed(pid_file, port_alive, monkeypatch):
    """The dangerous skew: our stale pidfile plus somebody else's live daemon.

    Reporting "no daemon" here is what lets QUIT claim success against a daemon
    it never touched.
    """
    pid_file.write_text("999999")
    monkeypatch.setattr(cli.os, "kill", fake_kill(set()))

    outcome = cli.shutdown_daemon()

    assert outcome["result"] == "unit_managed"


def test_garbage_pidfile_does_not_raise(pid_file, port_dead):
    pid_file.write_text("not-a-pid")

    outcome = cli.shutdown_daemon()

    assert outcome["result"] == "not_running"
    assert not pid_file.exists()


def test_shutdown_daemon_never_stops_the_model(pid_file, port_dead, monkeypatch):
    """It stops the control plane only — callers stop vLLM first, so a failed
    model stop can abort before the API that could retry it disappears."""
    pid_file.write_text("4242")
    alive = {4242}
    monkeypatch.setattr(cli.os, "kill", fake_kill(alive, on_term=lambda pid, s: s.discard(pid)))
    called = []
    monkeypatch.setattr(cli.AdminClient, "stop", lambda self, timeout=None: called.append(1))

    cli.shutdown_daemon()

    assert called == []
