"""Composition only: bindings, layout, reactives, and one-line worker methods.

`/hw` is fetched once at launch (it is the only source of NVLink peers);
`/gpu`+`/status` tick every 2 s behind the in-flight guard. Screens own their
own workers and are handed injected callables, so this module never learns what
a client is. `q`/`Q` route through QuitScreen, never Textual's default quit:
the app must not exit while a model it was asked to stop still holds VRAM.
"""
from __future__ import annotations

from textual import work
from textual.app import App, ComposeResult
from textual.reactive import reactive
from textual.widgets import Footer, Header
from textual.worker import Worker, WorkerState

from llmw.tui import glue, logs
from llmw.tui.models import (
    Baseline,
    Err,
    GpuSnapshot,
    GpuStatic,
    ModelRow,
    Ok,
    ServingState,
)
from llmw.tui.screens.dashboard import Dashboard
from llmw.tui.screens.deploy import DeployWizard
from llmw.tui.screens.model_list import ModelList
from llmw.tui.screens.quit import QuitScreen
from llmw.tui.screens.report import ReportScreen, report_text
from llmw.tui.theme import DEFAULT_THEME, THEMES
from llmw.tui.workers import InFlight, Workers

TELEMETRY = "telemetry"
HARDWARE = "hardware"
LOG_LINES = 6


class LlmwTui(App):
    """Reactives are the state store: Textual already gives replace-wholesale
    semantics plus watcher-driven refresh, so there is no hand-rolled AppState."""

    TITLE = "llmw — local LM manager"
    BINDINGS = [
        ("r", "refresh", "refresh"),
        ("m", "models", "models"),
        ("s", "stop", "stop model"),
        ("p", "report", "report"),
        ("a", "agent", "agent"),
        # `q` stops the model then exits; `Q` also shuts the daemon down.
        # Neither is Textual's default quit — this app must never exit while a
        # model it was asked to stop is still holding VRAM.
        ("q", "quit_llmw", "quit"),
        ("Q", "quit_full", "quit + daemon"),
    ]

    banner: reactive[str] = reactive("connecting…")
    serving: reactive[ServingState | None] = reactive(None)
    snapshot: reactive[GpuSnapshot | None] = reactive(None)
    statics: reactive[tuple[GpuStatic, ...]] = reactive(())

    def __init__(self, daemon_workers: Workers | None = None, tick_s: float = 2.0) -> None:
        super().__init__()
        # Not `self.workers`: Textual's App already owns that name for its
        # WorkerManager, and shadowing it breaks every @work call.
        self.daemon_workers = daemon_workers or Workers()
        self.tick_s = tick_s
        self._telemetry_flight = InFlight()
        # Not `self._logger`: Textual's MessagePump.log returns app._logger,
        # so binding that name replaces Textual's own logger.
        self._tui_log, self._ring = logs.setup()
        self.baseline: Baseline | None = None

    # -------- layout --------
    def compose(self) -> ComposeResult:
        yield Header()
        yield Dashboard()
        yield Footer()

    def on_load(self) -> None:
        """Register before the first paint so nothing flashes Textual's default."""
        for theme in THEMES:
            self.register_theme(theme)
        self.theme = DEFAULT_THEME

    def on_mount(self) -> None:
        self._tui_log.info("app.mount")
        self._hardware_worker()
        self.poll_telemetry()
        self.set_interval(self.tick_s, self.poll_telemetry)

    # -------- workers (single delegations; all HTTP lives in workers.py) --------
    @work(thread=True, group=HARDWARE)
    def _hardware_worker(self):
        return self.daemon_workers.hardware()

    @work(thread=True, group=TELEMETRY)
    def _telemetry_worker(self):
        return self.daemon_workers.telemetry()

    def poll_telemetry(self) -> None:
        """Skip, never queue: a slow tick costs one frame, not a backlog."""
        if self._telemetry_flight.busy:
            self._tui_log.info("app.tick skipped — telemetry still in flight")
            return
        self._telemetry_flight.claim(self._telemetry_worker())

    def action_refresh(self) -> None:
        self.poll_telemetry()

    # -------- screens --------
    def action_models(self) -> None:
        self.push_screen(ModelList(self.daemon_workers.catalog), self._model_chosen)

    def _model_chosen(self, row: ModelRow | None) -> None:
        if row is None:
            return
        self.push_screen(
            DeployWizard(
                repo=row.repo,
                plan_fn=self.daemon_workers.plan,
                serve_fn=self.daemon_workers.serve,
                status_fn=self.daemon_workers.status,
                serving=self.serving,
            ),
            lambda _ok: self.poll_telemetry(),
        )

    def action_agent(self) -> None:
        """The pinball screen. Imported here, not at module scope: the agent
        package pulls in the data-plane client, and the manager UI must still
        start when no model is served at all."""
        from llmw.tui.screens.agent import AgentScreen

        self.push_screen(AgentScreen())

    def action_report(self) -> None:
        self.push_screen(ReportScreen(report_text(self.snapshot, self.statics, self.serving)))

    def action_stop(self) -> None:
        self._push_quit(full=False, exit_after=False)

    def action_quit_llmw(self) -> None:
        self._push_quit(full=False, exit_after=True)

    def action_quit_full(self) -> None:
        self._push_quit(full=True, exit_after=True)

    def _push_quit(self, *, full: bool, exit_after: bool) -> None:
        self.push_screen(QuitScreen(
            serving=self.serving,
            baseline=self.baseline,
            stop_fn=self.daemon_workers.stop,
            snapshot_fn=self.daemon_workers.gpu,
            shutdown_fn=_shutdown_daemon,
            full=full,
            exit_after=exit_after,
        ))

    # -------- worker → reactive handoff (runs on the event loop) --------
    def on_worker_state_changed(self, event: Worker.StateChanged) -> None:
        group = event.worker.group
        if group not in (TELEMETRY, HARDWARE):
            return
        if event.state in (WorkerState.ERROR, WorkerState.CANCELLED):
            if group == TELEMETRY:
                self._telemetry_flight.release()
                self.banner = "telemetry worker failed — see log"
            return
        if event.state is not WorkerState.SUCCESS:
            return
        if group == HARDWARE:
            self._apply_hardware(event.worker.result)
            return
        self._telemetry_flight.release()
        self._apply_telemetry(event.worker.result)

    def _apply_hardware(self, result) -> None:
        """Static profile is optional: without it the cards simply lose their
        NVLink labels, so a failure must not blank the dashboard."""
        if isinstance(result, Ok):
            self.statics = result.value
        elif isinstance(result, Err):
            self._tui_log.error(f"app.hardware {result.code}: {result.message}")

    def _apply_telemetry(self, result) -> None:
        if isinstance(result, Err):
            self.banner = f"{result.code}: {result.message}"
            return
        if isinstance(result, Ok):
            snapshot, serving = result.value
            self.serving = serving
            self.snapshot = snapshot
            self._capture_baseline(snapshot, serving)
            gpus = len(snapshot.gpus)
            self.banner = f"daemon ok — {gpus} GPU{'s' if gpus != 1 else ''}"

    def _capture_baseline(self, snapshot: GpuSnapshot, serving: ServingState) -> None:
        """Baseline is VRAM at launch *minus* what our own served pid holds — a
        plain launch-time reading would include the model, and the QUIT verify
        would then pass even against a stop that silently failed.

        Captured once, but **deferred** while a model is running whose pid NVML
        has not attributed yet: subtracting nothing there yields a baseline tens
        of GB too high, which is the same vacuous check by another route. Seen
        live on 2026-08-13 — a freshly deployed model gave baseline 23,613 MB on
        the GPU it was loaded on.
        """
        if self.baseline is not None:
            return
        if serving.running and not glue.pid_attributed(snapshot, serving.pid):
            self._tui_log.info(f"app.baseline deferred — NVML has not attributed pid {serving.pid} yet")
            return
        self.baseline = glue.baseline(snapshot, serving.pid if serving.running else None)

    # -------- watchers --------
    def watch_banner(self, value: str) -> None:
        self._with_dashboard(lambda d: d.show_banner(value))

    def watch_serving(self, value: ServingState | None) -> None:
        self._with_dashboard(lambda d: d.show_serving(value))

    def watch_snapshot(self, value: GpuSnapshot | None) -> None:
        if value is None:
            return
        serve_pid = self.serving.pid if self.serving else None
        self._with_dashboard(lambda d: d.show_snapshot(value, self.statics, serve_pid))
        self._with_dashboard(lambda d: d.show_log(tuple(self._ring.tail(LOG_LINES))))

    def watch_statics(self, _value: tuple[GpuStatic, ...]) -> None:
        if self.snapshot is not None:
            self.watch_snapshot(self.snapshot)

    def _with_dashboard(self, fn) -> None:
        """Watchers can fire before compose() has mounted anything."""
        if not self.is_running:
            return
        for dashboard in self.query(Dashboard):
            fn(dashboard)

    # -------- errors --------
    def _handle_exception(self, error: Exception) -> None:
        """The one place an unhandled exception is recorded.

        `on_exception` is not a Textual hook — there is no such event, so a
        handler by that name is dead code. `App._handle_exception` is the real
        entry point: it sets return code 1, restores the terminal and renders
        the traceback. We log first, then delegate; the crash still reaches the
        user, but it also reaches `tui.log`.

        Overriding a private method is why `textual>=8,<9` has an upper bound.
        `test_app.py` fails loudly if the name moves.
        """
        self._tui_log.error(f"app.exception {type(error).__name__}: {error}")
        super()._handle_exception(error)


def _shutdown_daemon() -> dict:
    """Imported lazily: `cli` imports this package, so a module-level import
    here would close the cycle."""
    from llmw.cli import shutdown_daemon

    return shutdown_daemon()


def run_tui(daemon_workers: Workers | None = None) -> int:
    app = LlmwTui(daemon_workers=daemon_workers)
    app.run()
    return int(app.return_code or 0)
