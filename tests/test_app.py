"""App shell under Textual's pilot. No daemon: a fake Workers is injected.

These prove the thread→event-loop handoff, not the layout: a worker returns a
Result, `on_worker_state_changed` assigns the reactive, watchers render. If that
path breaks, every later segment renders stale data forever.
"""
from __future__ import annotations

import pytest
from textual.app import App

from llmw.tui.app import LlmwTui
from llmw.tui.glue import gpu_snapshot, serving_state
from llmw.tui.screens.dashboard import serving_text as _serving_line
from llmw.tui.models import Err, Ok, ServingState
from llmw.tui.workers import DAEMON_DOWN

asyncio_test = pytest.mark.asyncio


class StubWorkers:
    """Stands in for Workers: no client, no HTTP, scripted Result."""

    def __init__(self, result, hardware_result=None):
        self.result = result
        self.hardware_result = hardware_result if hardware_result is not None else Ok(())
        self.calls = 0
        self.hardware_calls = 0

    def telemetry(self):
        self.calls += 1
        return self.result

    def hardware(self):
        self.hardware_calls += 1
        return self.hardware_result


def ok_telemetry(wire):
    return Ok((gpu_snapshot(wire("gpu")), serving_state(wire("status"))))


@asyncio_test
async def test_banner_reports_gpu_count_after_a_successful_tick(wire):
    app = LlmwTui(daemon_workers=StubWorkers(ok_telemetry(wire)), tick_s=1000)
    async with app.run_test() as pilot:
        await pilot.pause()
        assert "4 GPUs" in app.banner


@asyncio_test
async def test_serving_line_renders_the_active_model(wire):
    app = LlmwTui(daemon_workers=StubWorkers(ok_telemetry(wire)), tick_s=1000)
    async with app.run_test() as pilot:
        await pilot.pause()
        assert app.serving is not None
        assert app.serving.running is True


@asyncio_test
async def test_daemon_down_becomes_a_banner_not_a_crash(wire):
    app = LlmwTui(daemon_workers=StubWorkers(Err(DAEMON_DOWN, "daemon unreachable — retrying")), tick_s=1000)
    async with app.run_test() as pilot:
        await pilot.pause()
        assert DAEMON_DOWN in app.banner
        assert app.snapshot is None


@asyncio_test
async def test_refresh_key_triggers_another_fetch(wire):
    stub = StubWorkers(ok_telemetry(wire))
    app = LlmwTui(daemon_workers=stub, tick_s=1000)
    async with app.run_test() as pilot:
        await pilot.pause()
        before = stub.calls
        await pilot.press("r")
        await pilot.pause()
        assert stub.calls > before


def test_serving_line_for_idle_rig():
    assert _serving_line(ServingState(running=False)) == "serving: nothing active"


def test_serving_line_distinguishes_unknown_health():
    line = _serving_line(ServingState(running=True, healthy=None, repo="a/b", engine="vllm", port=8000))
    assert "unknown" in line


def test_serving_line_before_the_first_tick():
    assert _serving_line(None) == "serving: unknown"


def test_unhandled_exception_is_logged_and_delegated(monkeypatch, wire):
    """`on_exception` is not a Textual hook; `_handle_exception` is. If Textual
    renames it, this fails instead of the crash log silently going missing."""
    delegated = []
    monkeypatch.setattr(App, "_handle_exception", lambda self, error: delegated.append(error))
    app = LlmwTui(daemon_workers=StubWorkers(ok_telemetry(wire)))
    logged = []
    monkeypatch.setattr(app._tui_log, "error", lambda msg: logged.append(msg))

    boom = ValueError("boom")
    app._handle_exception(boom)

    assert delegated == [boom]
    assert logged and "ValueError" in logged[0]


# ---------- key bindings open the right screen ----------
def _rows_ok():
    from llmw.tui.models import ModelRow
    return Ok((ModelRow(repo="org/model", downloaded=True),))


class ScreenStub(StubWorkers):
    """Adds the calls the modals need, still without a client."""

    def catalog(self):
        return _rows_ok()

    def plan(self, repo):
        from llmw.tui.models import DeployPlan
        return Ok(DeployPlan(repo=repo))

    def serve(self, repo):
        return Ok({"pid": 1})

    def status(self):
        return Ok(serving_state({"running": False}))

    def stop(self):
        return Ok({"stopped": True})

    def gpu(self):
        return Ok(gpu_snapshot({"gpus": [], "ts": 1.0}))


def screen_app(wire):
    return LlmwTui(daemon_workers=ScreenStub(ok_telemetry(wire)), tick_s=1000)


@asyncio_test
async def test_m_opens_the_model_list(wire):
    from llmw.tui.screens.model_list import ModelList

    app = screen_app(wire)
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("m")
        await pilot.pause()
        assert isinstance(app.screen, ModelList)


@asyncio_test
async def test_p_opens_the_report(wire):
    from llmw.tui.screens.report import ReportScreen

    app = screen_app(wire)
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("p")
        await pilot.pause()
        assert isinstance(app.screen, ReportScreen)


@asyncio_test
async def test_q_opens_the_quit_confirm_rather_than_exiting(wire):
    """Textual's default `q` quits outright; ours must always confirm first."""
    from llmw.tui.screens.quit import QuitScreen

    app = screen_app(wire)
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("q")
        await pilot.pause()
        assert isinstance(app.screen, QuitScreen)
        assert app.screen.full is False
        assert app.is_running


@asyncio_test
async def test_shift_q_asks_for_the_full_shutdown(wire):
    from llmw.tui.screens.quit import QuitScreen

    app = screen_app(wire)
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("Q")
        await pilot.pause()
        assert isinstance(app.screen, QuitScreen)
        assert app.screen.full is True


@asyncio_test
async def test_s_stops_without_exiting(wire):
    from llmw.tui.screens.quit import QuitScreen

    app = screen_app(wire)
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("s")
        await pilot.pause()
        assert isinstance(app.screen, QuitScreen)
        assert app.screen.exit_after is False


@asyncio_test
async def test_baseline_is_captured_once_and_excludes_our_own_model(wire):
    app = screen_app(wire)
    async with app.run_test() as pilot:
        await pilot.pause()
        for _ in range(20):
            if app.baseline is not None:
                break
            await pilot.pause(0.1)
        assert app.baseline is not None
        assert app.baseline.serve_pid == app.serving.pid
        # Our model holds ~23.5 GB per card; the baseline must be far below that.
        assert max(app.baseline.vram_mb) < 1024
        first = app.baseline
        app.action_refresh()
        await pilot.pause()
        assert app.baseline is first


# ---------- baseline must never be captured before NVML attributes the pid ----------
def _snapshot_with(pid_listed: bool, used_gb: float = 23.5):
    from llmw.tui.models import GpuCard, GpuProc, GpuSnapshot

    procs = (GpuProc(pid=262087, vram_mb=23000.0),) if pid_listed else ()
    return GpuSnapshot(
        gpus=(GpuCard(
            index=0, name="g", gpu_util_pct=0, vram_used_gb=used_gb, vram_total_gb=24.0,
            temp_c=40, power_w=None, power_limit_w=None, fan_pct=None, procs=procs,
        ),),
        ts=1.0,
    )


def _serving_running():
    from llmw.tui.models import ServingState

    return ServingState(running=True, healthy=True, repo="org/model", pid=262087, port=8000)


class SequenceWorkers(StubWorkers):
    """Yields a scripted list of telemetry results, one per tick."""

    def __init__(self, results):
        super().__init__(results[0])
        self._results = list(results)

    def telemetry(self):
        self.calls += 1
        return self._results.pop(0) if len(self._results) > 1 else self._results[0]


@asyncio_test
async def test_baseline_is_deferred_until_nvml_attributes_the_serving_pid():
    """A baseline taken in that window is ~23 GB too high, which makes the QUIT
    verify pass unconditionally — seen live on 2026-08-13."""
    unattributed = Ok((_snapshot_with(pid_listed=False), _serving_running()))
    app = LlmwTui(daemon_workers=StubWorkers(unattributed), tick_s=1000)
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.pause()
        assert app.snapshot is not None
        assert app.baseline is None


@asyncio_test
async def test_baseline_is_captured_once_the_pid_appears():
    results = [
        Ok((_snapshot_with(pid_listed=False), _serving_running())),
        Ok((_snapshot_with(pid_listed=True), _serving_running())),
    ]
    app = LlmwTui(daemon_workers=SequenceWorkers(results), tick_s=1000)
    async with app.run_test() as pilot:
        await pilot.pause()
        assert app.baseline is None
        app.action_refresh()
        for _ in range(20):
            await pilot.pause(0.05)
            if app.baseline is not None:
                break
        assert app.baseline is not None
        # 23.5 GB used minus the 23,000 MB NVML attributes to us.
        assert app.baseline.vram_mb[0] == pytest.approx(23.5 * 1024 - 23000, abs=1)


@asyncio_test
async def test_baseline_is_taken_immediately_when_nothing_is_serving():
    from llmw.tui.models import ServingState

    idle = Ok((_snapshot_with(pid_listed=False, used_gb=0.4), ServingState(running=False)))
    app = LlmwTui(daemon_workers=StubWorkers(idle), tick_s=1000)
    async with app.run_test() as pilot:
        await pilot.pause()
        for _ in range(20):
            await pilot.pause(0.05)
            if app.baseline is not None:
                break
        assert app.baseline is not None
        assert app.baseline.serve_pid is None


# ---------- theme ----------
@asyncio_test
async def test_lilac_theme_is_registered_and_applied(wire):
    from llmw.tui.theme import DEFAULT_THEME

    app = screen_app(wire)
    async with app.run_test() as pilot:
        await pilot.pause()
        assert app.theme == DEFAULT_THEME
        assert "lilac" in app.available_themes
        assert "lilac-light" in app.available_themes


@asyncio_test
async def test_theme_variables_resolve_for_both_variants(wire):
    """A token defined in only one variant renders one theme's text on the
    other theme's ground."""
    from llmw.tui.theme import LILAC, LILAC_LIGHT

    app = screen_app(wire)
    async with app.run_test() as pilot:
        await pilot.pause()
        for name in ("lilac", "lilac-light"):
            app.theme = name
            await pilot.pause()
            variables = app.get_css_variables()
            for token in ("primary", "accent", "success", "warning", "error", "text-muted"):
                assert variables.get(token), f"{token} missing in {name}"
        assert LILAC.dark is True
        assert LILAC_LIGHT.dark is False
