"""The three flows where a mistake costs a model or 90 GB of VRAM.

Run under the pilot with injected callables — no daemon, no GPU. What is being
pinned here is sequencing, not rendering:

  * MODEL LIST refuses to hand a non-downloaded repo to the wizard.
  * DEPLOY issues exactly one `/serve` no matter how often Confirm is pressed.
  * DEPLOY only calls `running == False` a death *after* the spawn returned.
  * QUIT does not exit when the stop failed.
"""
from __future__ import annotations

import pytest
from textual.app import App
from textual.widgets import Button, DataTable

from llmw.tui.models import (
    Baseline,
    DeployPlan,
    Err,
    GpuCard,
    GpuProc,
    GpuSnapshot,
    ModelRow,
    Ok,
    ServingState,
)
from llmw.tui.screens.deploy import DeployWizard
from llmw.tui.screens.model_list import ModelList
from llmw.tui.screens.quit import QuitScreen

asyncio_test = pytest.mark.asyncio


class Host(App):
    """Bare app whose only job is to host one screen under the pilot."""

    def __init__(self, screen):
        super().__init__()
        self._screen = screen
        self.dismissed = "unset"

    def on_mount(self):
        self.push_screen(self._screen, lambda value: setattr(self, "dismissed", value))


async def settle(pilot, times: int = 6):
    for _ in range(times):
        await pilot.pause()


def model_row(repo="org/model", downloaded=True, deployable=True, reason=None):
    return ModelRow(repo=repo, downloaded=downloaded, deployable=deployable, blocked_reason=reason)


def card(index=0, used_gb=1.0, procs=()):
    return GpuCard(
        index=index, name="g", gpu_util_pct=0, vram_used_gb=used_gb, vram_total_gb=24.0,
        temp_c=40, power_w=None, power_limit_w=None, fan_pct=None, procs=procs,
    )


# ---------- MODEL LIST ----------
@asyncio_test
async def test_model_list_renders_rows_from_the_injected_fetch():
    rows = (model_row("a/one"), model_row("b/two", downloaded=False, deployable=False, reason="not downloaded"))
    app = Host(ModelList(lambda: Ok(rows)))
    async with app.run_test() as pilot:
        await settle(pilot)
        assert app.screen.query_one(DataTable).row_count == 2


@asyncio_test
async def test_model_list_shows_the_error_instead_of_an_empty_table():
    app = Host(ModelList(lambda: Err("daemon_down", "daemon unreachable")))
    async with app.run_test() as pilot:
        await settle(pilot)
        assert app.screen.query_one(DataTable).row_count == 0


@asyncio_test
async def test_model_list_refuses_to_choose_a_non_downloaded_row():
    """`/serve` on an absent repo silently starts a multi-hour download."""
    rows = (model_row("b/two", downloaded=False, deployable=False, reason="not downloaded — run `llmw pull`"),)
    app = Host(ModelList(lambda: Ok(rows)))
    async with app.run_test() as pilot:
        await settle(pilot)
        app.screen.action_choose()
        await settle(pilot)
        assert app.dismissed == "unset"


@asyncio_test
async def test_model_list_dismisses_with_the_chosen_row():
    rows = (model_row("a/one"),)
    app = Host(ModelList(lambda: Ok(rows)))
    async with app.run_test() as pilot:
        await settle(pilot)
        app.screen.action_choose()
        await settle(pilot)
        assert app.dismissed is not None and app.dismissed.repo == "a/one"


# ---------- DEPLOY ----------
class DeployStub:
    def __init__(self, statuses):
        self.statuses = list(statuses)
        self.serve_calls = 0
        self.plan_calls = 0

    def plan(self, repo):
        self.plan_calls += 1
        return Ok(DeployPlan(repo=repo, engine="vllm", args=("--tensor-parallel-size", "2")))

    def serve(self, repo):
        self.serve_calls += 1
        return Ok({"pid": 123})

    def status(self):
        if len(self.statuses) > 1:
            return self.statuses.pop(0)
        return self.statuses[0]


def wizard_for(stub, serving=None):
    return DeployWizard(
        repo="org/model", plan_fn=stub.plan, serve_fn=stub.serve,
        status_fn=stub.status, serving=serving,
    )


@asyncio_test
async def test_wizard_enables_confirm_only_after_the_plan_arrives():
    stub = DeployStub([Ok(ServingState(running=False))])
    app = Host(wizard_for(stub))
    async with app.run_test() as pilot:
        await settle(pilot)
        assert stub.plan_calls == 1
        assert app.screen.query_one("#deploy-confirm", Button).disabled is False


@asyncio_test
async def test_a_failed_plan_never_enables_confirm():
    class Failing(DeployStub):
        def plan(self, repo):
            return Err("plan_failed", "500")

    stub = Failing([Ok(ServingState(running=False))])
    app = Host(wizard_for(stub))
    async with app.run_test() as pilot:
        await settle(pilot)
        assert app.screen.query_one("#deploy-confirm", Button).disabled is True
        assert stub.serve_calls == 0


@asyncio_test
async def test_repeated_confirms_issue_exactly_one_serve():
    """`replace=True` means a second /serve SIGTERMs what the first launched."""
    stub = DeployStub([Ok(ServingState(running=True, healthy=False))])
    app = Host(wizard_for(stub))
    async with app.run_test() as pilot:
        await settle(pilot)
        app.screen.confirm()
        app.screen.confirm()
        app.screen.confirm()
        await settle(pilot)
        assert stub.serve_calls == 1


@asyncio_test
async def test_a_healthy_status_finishes_the_wizard():
    stub = DeployStub([Ok(ServingState(running=True, healthy=True, repo="org/model", port=8000))])
    app = Host(wizard_for(stub))
    async with app.run_test() as pilot:
        await settle(pilot)
        app.screen.confirm()
        await settle(pilot, times=10)
        assert app.dismissed is True


@asyncio_test
async def test_not_running_before_the_spawn_is_not_treated_as_death():
    """`{"running": false}` is what an idle rig reports too — only after /serve
    returns a pid does it mean the model died."""
    stub = DeployStub([Ok(ServingState(running=False))])
    wizard = wizard_for(stub)
    app = Host(wizard)
    async with app.run_test() as pilot:
        await settle(pilot)
        assert wizard.state != "failed"
        assert app.dismissed == "unset"


@asyncio_test
async def test_not_running_after_the_spawn_is_a_failure():
    stub = DeployStub([Ok(ServingState(running=False))])
    wizard = wizard_for(stub)
    app = Host(wizard)
    async with app.run_test() as pilot:
        await settle(pilot)
        wizard.confirm()
        await settle(pilot, times=10)
        assert wizard.state == "failed"


@asyncio_test
async def test_a_daemon_blip_during_load_does_not_fail_the_deploy():
    stub = DeployStub([Err("daemon_down", "unreachable"), Ok(ServingState(running=True, healthy=False))])
    wizard = wizard_for(stub)
    app = Host(wizard)
    async with app.run_test() as pilot:
        await settle(pilot)
        wizard.confirm()
        await settle(pilot, times=10)
        assert wizard.state == "deploying"


# ---------- QUIT ----------
class QuitStub:
    def __init__(self, stop_result, snapshots, shutdown=None):
        self.stop_result = stop_result
        self.snapshots = list(snapshots)
        self.shutdown_calls = 0
        self._shutdown = shutdown or {"result": "stopped", "message": "admin daemon stopped"}

    def stop(self):
        return self.stop_result

    def gpu(self):
        return self.snapshots[0] if len(self.snapshots) == 1 else self.snapshots.pop(0)

    def shutdown(self):
        self.shutdown_calls += 1
        return self._shutdown


def quit_for(stub, *, full=False, exit_after=True, baseline=None, serving=None):
    return QuitScreen(
        serving=serving or ServingState(running=True, repo="org/model", pid=1, port=8000),
        baseline=baseline or Baseline(vram_mb=(1024.0,), serve_pid=1),
        stop_fn=stub.stop, snapshot_fn=stub.gpu, shutdown_fn=stub.shutdown,
        full=full, exit_after=exit_after,
    )


@asyncio_test
async def test_quit_does_not_exit_when_the_stop_failed():
    """The model may still hold VRAM and the daemon is the only thing that can
    stop it. Exiting here is how 90 GB gets stranded."""
    stub = QuitStub(Err("timeout", "no answer"), [Ok(GpuSnapshot(gpus=(card(used_gb=0.1),), ts=1.0))])
    screen = quit_for(stub)
    app = Host(screen)
    async with app.run_test() as pilot:
        await settle(pilot)
        screen.confirm()
        await settle(pilot, times=10)
        assert screen.failed is True
        assert app.is_running


@asyncio_test
async def test_quit_verifies_vram_before_touching_the_daemon():
    released = Ok(GpuSnapshot(gpus=(card(used_gb=0.1),), ts=1.0))
    stub = QuitStub(Ok({"stopped": True}), [released], shutdown={"result": "stopped", "message": "daemon stopped"})
    screen = quit_for(stub, full=True)
    app = Host(screen)
    async with app.run_test() as pilot:
        await settle(pilot)
        screen.confirm()
        for _ in range(60):
            await pilot.pause(0.1)
            if stub.shutdown_calls:
                break
        assert screen.released is True
        assert stub.shutdown_calls == 1


@asyncio_test
async def test_plain_quit_leaves_the_daemon_alone():
    released = Ok(GpuSnapshot(gpus=(card(used_gb=0.1),), ts=1.0))
    stub = QuitStub(Ok({"stopped": True}), [released])
    screen = quit_for(stub, full=False)
    app = Host(screen)
    async with app.run_test() as pilot:
        await settle(pilot)
        screen.confirm()
        for _ in range(40):
            await pilot.pause(0.1)
            if not app.is_running:
                break
        assert stub.shutdown_calls == 0


@asyncio_test
async def test_stop_mode_stays_in_the_ui():
    released = Ok(GpuSnapshot(gpus=(card(used_gb=0.1),), ts=1.0))
    stub = QuitStub(Ok({"stopped": True}), [released])
    screen = quit_for(stub, exit_after=False)
    app = Host(screen)
    async with app.run_test() as pilot:
        await settle(pilot)
        screen.confirm()
        for _ in range(40):
            await pilot.pause(0.1)
            if app.dismissed != "unset":
                break
        assert app.is_running
        assert screen.released is True


@asyncio_test
async def test_vram_still_held_is_reported_not_hidden():
    """A model that ignored SIGTERM still shows in the summary."""
    held = Ok(GpuSnapshot(gpus=(card(used_gb=23.0, procs=(GpuProc(pid=1, vram_mb=23000.0),)),), ts=1.0))
    stub = QuitStub(Ok({"stopped": True}), [held])
    screen = quit_for(stub, exit_after=False, baseline=Baseline(vram_mb=(100.0,), serve_pid=1))
    app = Host(screen)
    async with app.run_test() as pilot:
        await settle(pilot)
        screen.confirm()
        for _ in range(80):
            await pilot.pause(0.1)
            if app.dismissed != "unset":
                break
        assert screen.released is False
