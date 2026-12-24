"""No usable NVIDIA card: a plain line or the reason on screen, never a traceback.

NVML is replaced call by call, so these run with and without the library.
"""
from __future__ import annotations

import pytest

from llmw import cli, hardware
from llmw.tui.app import LlmwTui
from llmw.tui.models import GpuSnapshot, Ok
from llmw.tui.glue import gpu_snapshot, serving_state
from tests._stack import Stack
from tests.test_dashboard_widgets import StubWorkers, settled


def fail(*args):
    raise hardware.pynvml.NVMLError(hardware.pynvml.NVML_ERROR_UNKNOWN)


def nvml(monkeypatch, init=lambda: None, count=lambda: 0):
    monkeypatch.setattr(cli, "_client", lambda: None)
    monkeypatch.setattr(hardware.pynvml, "nvmlInit", init)
    monkeypatch.setattr(hardware.pynvml, "nvmlShutdown", lambda: None)
    monkeypatch.setattr(hardware.pynvml, "nvmlDeviceGetCount", count)


def test_monitor_when_the_device_count_fails(monkeypatch, capsys):
    nvml(monkeypatch, count=fail)
    assert cli.main(["monitor", "--once"]) == 0
    assert "No NVIDIA card can be read: " in capsys.readouterr().out


def test_monitor_says_that_no_card_was_found(monkeypatch, capsys):
    nvml(monkeypatch)
    assert cli.main(["monitor", "--once"]) == 0
    out = capsys.readouterr().out
    assert "No NVIDIA card was found" in out and "clocks SM/MEM" not in out


def test_hw_without_nvml_is_one_line(monkeypatch, capsys, tmp_path):
    nvml(monkeypatch, init=fail)
    assert cli.main(["hw"]) == 1
    captured = capsys.readouterr()
    assert captured.err.startswith("No NVIDIA card can be read: ") and captured.err.count("\n") == 1
    assert captured.out == ""
    # the same through the daemon: the CLI prints the daemon's `detail`
    detect = hardware.detect
    stack = Stack(monkeypatch, tmp_path)
    monkeypatch.setattr(hardware, "detect", detect)  # Stack puts a stand-in here
    try:
        answer = stack.get("/hw")
        assert answer.status_code == 503
        assert answer.json()["detail"].startswith("No NVIDIA card can be read: ")
    finally:
        stack.stop()


@pytest.mark.asyncio
async def test_dashboard_shows_why_there_are_no_cards(wire):
    snapshot = GpuSnapshot(gpus=(), ts=1.0, error="Driver Not Loaded")
    workers = StubWorkers(Ok((snapshot, serving_state(wire("status")))), Ok(()))
    app = LlmwTui(daemon_workers=workers, tick_s=1000)
    async with app.run_test() as pilot:
        await settled(pilot, app)
        line = app.query_one("#gpu-error")
        assert "Driver Not Loaded" in str(line.content) and line.display
        app.snapshot = gpu_snapshot(wire("gpu"))
        await pilot.pause()
        assert not line.display
