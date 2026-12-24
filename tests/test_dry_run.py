"""`use --dry-run` changes nothing; a failed `use --preempt` gives the desktop back, once.

Every call that would touch the system is replaced; no desktop, process or card is used.
"""
from __future__ import annotations

import sys

import pytest

from llmw import autoconfig, catalog, cli, client, downloader, hardware, preempt, tokens
from llmw.backends import base
from tests._stack import Stack

REAL_CLIENT = cli._client


@pytest.fixture
def stack(monkeypatch, tmp_path):
    stack = Stack(monkeypatch, tmp_path)
    yield stack
    stack.stop()


@pytest.fixture
def system(monkeypatch, tmp_path):
    """One running desktop and one card program, both made up; returns what was asked of them."""
    seen: list[str] = []

    def no_real_call(*a, **kw):
        raise AssertionError(f"a real system call: {a}")

    monkeypatch.setattr(preempt.subprocess, "run", no_real_call)
    monkeypatch.setattr(preempt, "PREEMPT_STATE_PATH", tmp_path / "preempt-state.json")
    monkeypatch.setattr(preempt, "_systemctl", lambda *a: (0 if a[-1] == "display-manager.service" else 3, ""))
    monkeypatch.setattr(preempt, "_systemctl_with_sudo", lambda verb, unit: (seen.append(verb), (0, ""))[1])
    cards = [{"pid": 999999999, "name": "made-up-server", "vram_mb": 100.0}]
    monkeypatch.setattr(preempt, "_gpu_compute_pids", lambda: list(cards))
    monkeypatch.setattr(preempt, "_query_gpu_pids", lambda: list(cards))
    monkeypatch.setattr(preempt, "_kill_pid", lambda *a, **kw: seen.append("kill") or cards.clear() or True)
    monkeypatch.setattr(preempt, "_wait_gpus_clear", lambda *a, **kw: True)
    return seen


def recorders(monkeypatch) -> list[str]:
    seen: list[str] = []
    for owner, name in ((downloader, "ensure_downloaded"), (preempt, "preempt"), (preempt, "restore"),
                        (base.SubprocessBackend, "start"), (catalog, "_save_raw")):
        monkeypatch.setattr(owner, name, lambda *a, name=name, **kw: seen.append(name))
    return seen


def tree(root) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() if p.is_file() else b"" for p in root.rglob("*")}


@pytest.mark.parametrize("model", ["vllm_model", "llama_model"])
def test_dry_run_with_preempt_only_prints(monkeypatch, capsys, stack, system, model):
    repo = getattr(stack, model)()
    calls = recorders(monkeypatch)
    before = tree(stack.root)
    assert cli.main(["use", repo, "--dry-run", "--preempt"]) == 0
    captured = capsys.readouterr()
    assert "would stop display-manager.service" in captured.err
    assert "would end pid=999999999 name=made-up-server" in captured.err
    assert '"engine"' in captured.out
    assert calls == [] and system == [] and tree(stack.root) == before


def test_dry_run_creates_no_key_and_no_folder(monkeypatch, capsys, stack, system):
    repo = stack.vllm_model()
    (stack.data / "api_token").unlink()
    stack.logs.rmdir()
    monkeypatch.setattr(cli, "_client", REAL_CLIENT)
    monkeypatch.setattr(client, "ADMIN_PORT", stack.port)  # nothing listens: no daemon
    before = tree(stack.root)
    assert cli.main(["use", repo, "--dry-run", "--preempt"]) == 0
    assert system == [] and tree(stack.root) == before


def test_dry_run_leaves_a_broken_catalog_alone(monkeypatch, capsys, stack, system):
    repo = stack.vllm_model()
    stack.catalog_file.write_text("{ broken")
    before = tree(stack.root)
    cli.main(["use", repo, "--dry-run"])
    assert tree(stack.root) == before


def test_daemon_plan_writes_nothing(monkeypatch, stack):
    repo = stack.vllm_model()
    calls = recorders(monkeypatch)
    before = tree(stack.root)
    assert stack.get("/plan", repo=repo).status_code == 200
    assert calls == [] and tree(stack.root) == before


def fail(error):
    def raiser(*a, **kw):
        raise error
    return raiser


def started_server(monkeypatch, events, healthy):
    state = base.ActiveState(repo="r", pid=1, port=1, engine="vllm", log_path="l", started_at=0.0, args=[])
    monkeypatch.setattr(base.SubprocessBackend, "start", lambda *a, **kw: state)
    monkeypatch.setattr(base.SubprocessBackend, "stop", lambda *a, **kw: events.append("server stopped"))
    monkeypatch.setattr(base.SubprocessBackend, "wait_healthy", healthy)


@pytest.mark.parametrize("point", ["plan", "start", "preempt"])
@pytest.mark.parametrize("error", [RuntimeError("boom"), KeyboardInterrupt()], ids=["error", "ctrl-c"])
def test_failure_after_preempt_starts_the_desktop_once(monkeypatch, capsys, stack, system, point, error):
    repo = stack.vllm_model()
    owner, name = {"plan": (autoconfig, "plan"), "start": (base.SubprocessBackend, "start"),
                   "preempt": (preempt, "_wait_gpus_clear")}[point]
    monkeypatch.setattr(owner, name, fail(error))
    with pytest.raises(type(error)):
        cli.main(["use", repo, "--preempt"])
    assert system.count("stop") == 1 and system.count("start") == 1 and system[-1] == "start"


def test_ctrl_c_while_loading_stops_the_server_then_starts_the_desktop(monkeypatch, capsys, stack, system):
    repo = stack.vllm_model()
    started_server(monkeypatch, system, fail(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        cli.main(["use", repo, "--preempt"])
    assert system == ["stop", "kill", "server stopped", "start"]


def test_unhealthy_server_is_stopped_and_the_desktop_is_back_before_the_message(monkeypatch, stack, system):
    repo = stack.vllm_model()
    started_server(monkeypatch, system, lambda *a, **kw: False)
    monkeypatch.setattr(sys.stdout, "write", lambda s: (system.append("message") if "DID NOT" in s else None, len(s))[1])
    assert cli.main(["use", repo, "--preempt"]) == 1
    assert system == ["stop", "kill", "server stopped", "start", "message"]


def test_a_healthy_server_leaves_the_desktop_stopped(monkeypatch, capsys, stack, system):
    repo = stack.vllm_model()
    started_server(monkeypatch, system, lambda *a, **kw: True)
    assert cli.main(["use", repo, "--preempt"]) == 0
    assert system == ["stop", "kill"]


def test_dry_run_with_an_odd_name_leaves_a_broken_catalog_alone(stack, system):
    stack.catalog_file.write_text("{ broken")
    before = tree(stack.root)
    assert cli.main(["use", "bad name!", "--dry-run"]) == 2
    assert tree(stack.root) == before


def test_dry_run_through_the_daemon_creates_no_key(monkeypatch, capsys, stack, system):
    repo = stack.vllm_model()
    (stack.data / "api_token").unlink()

    class Daemon(client.AdminClient):
        def hw(self):
            assert self.token  # as the real call: the key is read for the request
            return {"gpus": [1]}

        def plan(self, *a, **kw):
            return {}

    monkeypatch.setattr(cli, "_client", Daemon)
    before = tree(stack.root)
    assert cli.main(["use", repo, "--dry-run"]) == 1
    assert "no API key yet" in capsys.readouterr().err and tree(stack.root) == before
