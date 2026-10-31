"""Dashboard widgets under the pilot: mounting, in-place refresh, and the
paths that only appear with a real widget tree.

The formatter rules are covered in test_dashboard.py; these are the assertions
that a pure function cannot make — that panels are reused rather than rebuilt,
that a card arriving with `error` still mounts, and that `/hw` landing after the
first snapshot repaints the NVLink labels instead of waiting for the next tick.
"""
from __future__ import annotations

import pytest

from llmw.tui.app import LlmwTui
from llmw.tui.glue import gpu_snapshot, serving_state
from llmw.tui.models import GpuCard, GpuSnapshot, GpuStatic, Ok
from llmw.tui.screens.dashboard import Dashboard, GpuCardPanel, GpuCards, ProcTable

asyncio_test = pytest.mark.asyncio


class StubWorkers:
    def __init__(self, telemetry_result, hardware_result):
        self._telemetry = telemetry_result
        self._hardware = hardware_result
        self.calls = 0

    def telemetry(self):
        self.calls += 1
        return self._telemetry

    def hardware(self):
        return self._hardware


def app_for(wire, statics=()):
    telemetry = Ok((gpu_snapshot(wire("gpu")), serving_state(wire("status"))))
    return LlmwTui(daemon_workers=StubWorkers(telemetry, Ok(statics)), tick_s=1000)


async def settled(pilot, app):
    for _ in range(40):
        if app.snapshot is not None:
            break
        await pilot.pause()
    await pilot.pause()


@asyncio_test
async def test_one_panel_is_mounted_per_gpu(wire):
    app = app_for(wire)
    async with app.run_test() as pilot:
        await settled(pilot, app)
        assert len(app.query(GpuCardPanel)) == 4


@asyncio_test
async def test_panels_are_updated_in_place_not_rebuilt(wire):
    """Remounting four widgets every 2 s would churn the whole layout."""
    app = app_for(wire)
    async with app.run_test() as pilot:
        await settled(pilot, app)
        first = {id(p) for p in app.query(GpuCardPanel)}
        app.action_refresh()
        await pilot.pause()
        await pilot.pause()
        assert {id(p) for p in app.query(GpuCardPanel)} == first


@asyncio_test
async def test_process_table_has_one_row_for_a_model_spread_over_four_gpus(wire):
    app = app_for(wire)
    async with app.run_test() as pilot:
        await settled(pilot, app)
        assert app.query_one(ProcTable).row_count == 1


@asyncio_test
async def test_hardware_arriving_late_repaints_the_cards(wire):
    statics = (GpuStatic(index=0, name="g0", uuid="u", vram_total_gb=24.0, nvlink_peers=(2,)),)
    app = app_for(wire, statics=statics)
    async with app.run_test() as pilot:
        await settled(pilot, app)
        panel = app.query_one("#gpu-0", GpuCardPanel)
        assert "NVL↔2" in str(panel.content)


@asyncio_test
async def test_an_unreachable_card_still_mounts(wire):
    broken = GpuSnapshot(
        gpus=(GpuCard(
            index=0, name="UNREACHABLE", gpu_util_pct=None, vram_used_gb=None,
            vram_total_gb=None, temp_c=None, power_w=None, power_limit_w=None,
            fan_pct=None, error="NVML handle lost",
        ),),
        ts=1.0,
    )
    app = LlmwTui(
        daemon_workers=StubWorkers(Ok((broken, serving_state(wire("status")))), Ok(())),
        tick_s=1000,
    )
    async with app.run_test() as pilot:
        await settled(pilot, app)
        panel = app.query_one("#gpu-0", GpuCardPanel)
        assert "unreachable" in str(panel.content)
        assert app.query_one(ProcTable).row_count == 0


@asyncio_test
async def test_dashboard_renders_before_any_data_arrives(wire):
    """Watchers can fire before compose() mounts; a blank dashboard is fine,
    a crash is not."""
    app = app_for(wire)
    async with app.run_test():
        assert app.query_one(Dashboard) is not None
        assert app.query_one(GpuCards) is not None
