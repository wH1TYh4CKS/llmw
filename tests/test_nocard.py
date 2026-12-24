"""Without a usable NVIDIA card: one plain line, and nothing downloaded, stopped or started.

NVML is replaced call by call, so these run with and without the library.
"""
from __future__ import annotations

import pytest

from llmw import cli, downloader, hardware, hub_search, preempt
from llmw.tui.app import LlmwTui
from llmw.tui.models import GpuSnapshot, Ok
from llmw.tui.glue import serving_state
from tests._stack import Stack
from tests.test_dashboard_widgets import StubWorkers, settled
from tests.test_nvml_gaps import fail, nvml

UNREADABLE = "No NVIDIA card can be read: "
NOT_FOUND = "No NVIDIA card was found"


class Hub:
    def raise_for_status(self):
        pass

    def json(self):
        return [{"id": "org/listed", "downloads": 5, "tags": [], "pipeline_tag": "text-generation"}]


@pytest.fixture
def stack(monkeypatch, tmp_path):
    detect = hardware.detect
    stack = Stack(monkeypatch, tmp_path)
    monkeypatch.setattr(hardware, "detect", detect)  # Stack puts a stand-in here
    monkeypatch.setattr(hub_search.requests, "get", lambda *a, **kw: Hub())
    monkeypatch.setattr(hub_search, "_size_gb", lambda *a: 1.0)
    yield stack
    stack.stop()


@pytest.fixture
def calls(monkeypatch):
    """What a download or a stopped display manager would have done."""
    seen: list[str] = []

    def record(name):
        def call(*args, **kwargs):
            seen.append(name)
            raise AssertionError(f"{name} must not run")

        return call

    monkeypatch.setattr(downloader, "ensure_downloaded", record("download"))
    monkeypatch.setattr(preempt, "preempt", record("preempt"))
    return seen


def test_unreadable_card_is_one_line_everywhere(monkeypatch, capsys, stack):
    nvml(monkeypatch, init=fail)
    repo = stack.vllm_model()
    for argv in (["search", "x", "--fit"], ["plan", repo], ["use", repo],
                 ["use", repo, "--dry-run"], ["ask-claude", repo]):
        assert cli.main(argv) == 1, argv
        captured = capsys.readouterr()
        assert captured.err.startswith(UNREADABLE) and captured.err.count("\n") == 1, argv
        assert captured.out == "", argv

    assert cli.main(["search", "x"]) == 0
    captured = capsys.readouterr()
    assert captured.err.startswith(UNREADABLE)
    assert "org/listed" in captured.out and " fit " not in captured.out

    for path, params in (("/search", {"q": "x", "fit": "true"}), ("/plan", {"repo": repo})):
        answer = stack.get(path, **params)
        assert answer.status_code == 503, path
        assert answer.json()["detail"].startswith(UNREADABLE), path
    answer = stack.client.post("/serve", json={"repo": repo, "wait": False}, headers=stack.headers)
    assert answer.status_code == 503 and answer.json()["detail"].startswith(UNREADABLE)
    answer = stack.get("/search", q="x")
    assert answer.status_code == 200 and answer.json()["hw_error"].startswith(UNREADABLE)
    assert [r["repo"] for r in answer.json()["results"]] == ["org/listed"]
    assert stack.started == []


@pytest.mark.parametrize("init, count", [(fail, lambda: 0), (lambda: None, lambda: 0)])
def test_hardware_is_looked_at_before_download_and_preempt(monkeypatch, capsys, stack, calls, init, count):
    nvml(monkeypatch, init=init, count=count)
    assert cli.main(["use", "org/absent", "--preempt"]) == 1
    assert "No NVIDIA card" in capsys.readouterr().err
    answer = stack.client.post("/serve", json={"repo": "org/absent"}, headers=stack.headers)
    assert answer.status_code == 503
    assert calls == []


@pytest.mark.asyncio
async def test_zero_cards_starts_nothing_and_says_so(monkeypatch, capsys, stack, wire):
    nvml(monkeypatch)
    for name, value in (("nvmlSystemGetDriverVersion", "580"), ("nvmlSystemGetCudaDriverVersion", 12090)):
        monkeypatch.setattr(hardware.pynvml, name, lambda value=value: value)
    repo = stack.vllm_model()
    assert cli.main(["use", repo, "--no-wait"]) == 1
    captured = capsys.readouterr()
    assert captured.err == NOT_FOUND + "\n" and "started" not in captured.out
    assert stack.started == []

    assert cli.main(["hw"]) == 0
    assert capsys.readouterr().err == NOT_FOUND + "\n"

    workers = StubWorkers(Ok((GpuSnapshot(gpus=(), ts=1.0), serving_state(wire("status")))), Ok(()))
    app = LlmwTui(daemon_workers=workers, tick_s=1000)
    async with app.run_test() as pilot:
        await settled(pilot, app)
        line = app.query_one("#gpu-error")
        assert str(line.content) == NOT_FOUND and line.display
