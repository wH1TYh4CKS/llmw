"""DEPLOY wizard: plan → confirm → spawn → progress.

Three rules this screen exists to enforce:

1. **No explicit stop before serve.** `backend.start(replace=True)` already
   stops the incumbent; a preceding `/stop` just doubles a 30 s teardown for
   nothing. The *warning* stays — the user must know what is about to die.
2. **Single-flight Confirm.** Skip-if-busy is client-side only; the daemon
   serializes inside the backend lock, and `replace=True` means a second
   Confirm cheerfully SIGTERMs the model the first Confirm just launched.
3. **Slowness is never a failure signal.** A 91 GB model legitimately takes
   minutes. The only failure is `running == False` *after* `/serve` returned a
   pid, or the user cancelling.
"""
from __future__ import annotations

from textual import work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Label, ProgressBar, Static
from textual.worker import Worker, WorkerState

from llmw.tokens import mask_text
from llmw.tui import logtail
from llmw.tui.models import DeployPlan, LogTail, ServingState
from llmw.tui.workers import InFlight

PLAN = "deploy-plan"
SERVE = "deploy-serve"
POLL = "deploy-poll"
POLL_SECONDS = 3.0
TAIL_LINES = 12

STATE_PLANNING = "planning"
STATE_CONFIRM = "confirm"
STATE_DEPLOYING = "deploying"
STATE_DONE = "done"
STATE_FAILED = "failed"


# ---------- pure formatters ----------
def parallel_text(plan: DeployPlan) -> str:
    """TP/PP as the plan actually expresses them: argv flags, not guesses."""
    args = list(plan.args)
    pairs = {}
    for flag in ("--tensor-parallel-size", "--pipeline-parallel-size", "--max-model-len", "-c"):
        if flag in args:
            index = args.index(flag)
            if index + 1 < len(args):
                pairs[flag] = args[index + 1]
    tp = pairs.get("--tensor-parallel-size")
    pp = pairs.get("--pipeline-parallel-size")
    ctx = pairs.get("--max-model-len") or pairs.get("-c")
    bits = []
    if tp:
        bits.append(f"TP={tp}")
    if pp:
        bits.append(f"PP={pp}")
    if ctx:
        bits.append(f"ctx={ctx}")
    return " · ".join(bits) or "engine defaults"


def devices_text(plan: DeployPlan) -> str:
    devices = plan.env.get("CUDA_VISIBLE_DEVICES")
    return f"GPUs {devices}" if devices else "GPUs: engine default"


def replace_warning(state: ServingState | None) -> str:
    """The incumbent dies when this deploy starts. Say so by name."""
    if state is None or not state.running or not state.repo:
        return ""
    return f"this will stop {state.repo} first"


def plan_lines(plan: DeployPlan, serving: ServingState | None) -> tuple[str, ...]:
    head = f"{plan.repo}  ({plan.engine or 'engine auto'})"
    body = [head, f"{parallel_text(plan)}   {devices_text(plan)}"]
    warning = replace_warning(serving)
    if warning:
        body.append(warning)
    body.extend(f"! {w}" for w in plan.warnings)
    body.extend(plan.explanation)
    return tuple(body)


def progress_text(state: ServingState | None, spawned: bool) -> str:
    """`running == False` is ambiguous before the spawn and fatal after it."""
    if state is None:
        return "waiting for the daemon…"
    if state.running and state.healthy:
        return f"serving {state.repo} on :{state.port}"
    if state.running:
        return "loading weights…"
    return "the model exited during load" if spawned else "starting…"


class DeployWizard(ModalScreen[bool]):
    """Dismisses True once the model is healthy, False on cancel or failure."""

    BINDINGS = [Binding("escape", "cancel", "cancel")]
    DEFAULT_CSS = """
    DeployWizard { align: center middle; }
    #deploy-box { width: 88%; height: 80%; border: round $primary 55%; background: $surface; }
    #deploy-plan { padding: 0 1; height: auto; }
    #deploy-status { padding: 0 1; height: auto; color: $warning; }
    #deploy-log { padding: 0 1; height: 1fr; color: $text-muted; }
    #deploy-buttons { height: auto; padding: 0 1; }
    """

    def __init__(self, repo: str, plan_fn, serve_fn, status_fn, serving: ServingState | None = None) -> None:
        """All three callables are injected blocking functions returning Result,
        so the wizard never sees a client and tests never open a socket."""
        super().__init__()
        self.repo = repo
        self._plan_fn = plan_fn
        self._serve_fn = serve_fn
        self._status_fn = status_fn
        self.serving = serving
        self.state = STATE_PLANNING
        self.plan: DeployPlan | None = None
        self.tail: LogTail | None = None
        self._spawned = False
        self._serve_flight = InFlight()
        self._poll_flight = InFlight()
        self._timer = None

    def compose(self) -> ComposeResult:
        with Vertical(id="deploy-box"):
            yield Static(f"planning {self.repo}…", id="deploy-plan")
            yield Static("", id="deploy-status")
            yield ProgressBar(id="deploy-progress", show_eta=False, total=None)
            yield Static("", id="deploy-log")
            with Horizontal(id="deploy-buttons"):
                yield Button("Confirm", id="deploy-confirm", variant="primary", disabled=True)
                yield Button("Cancel", id="deploy-cancel")

    def on_mount(self) -> None:
        self.query_one(ProgressBar).display = False
        self._plan_worker()

    # -------- plan --------
    @work(thread=True, group=PLAN)
    def _plan_worker(self):
        return self._plan_fn(self.repo)

    def _show_plan(self, result) -> None:
        if getattr(result, "ok", False) is False:
            self.state = STATE_FAILED
            self.query_one("#deploy-plan", Static).update(f"{result.code}: {result.message}")
            return
        self.plan = result.value
        self.state = STATE_CONFIRM
        self.query_one("#deploy-plan", Static).update("\n".join(plan_lines(self.plan, self.serving)))
        confirm = self.query_one("#deploy-confirm", Button)
        confirm.disabled = False
        confirm.focus()

    # -------- serve --------
    @work(thread=True, group=SERVE)
    def _serve_worker(self):
        return self._serve_fn(self.repo)

    def confirm(self) -> None:
        """Single-flight: the button is disabled *and* the handle is checked."""
        if self.state is not STATE_CONFIRM or self._serve_flight.busy:
            return
        self.state = STATE_DEPLOYING
        self.query_one("#deploy-confirm", Button).disabled = True
        self.query_one(ProgressBar).display = True
        self.query_one("#deploy-status", Static).update("starting…")
        self._serve_flight.claim(self._serve_worker())

    def _serve_started(self, result) -> None:
        if getattr(result, "ok", False) is False:
            self.state = STATE_FAILED
            self.query_one("#deploy-status", Static).update(f"{result.code}: {result.message}")
            self.query_one(ProgressBar).display = False
            return
        # Only now does `running == False` mean "died": before this point the
        # child does not exist yet and the wizard is not polling.
        self._spawned = True
        self._timer = self.set_interval(POLL_SECONDS, self.poll)
        self.poll()

    # -------- progress --------
    @work(thread=True, group=POLL)
    def _poll_worker(self):
        return self._status_fn()

    def poll(self) -> None:
        if self._poll_flight.busy:
            return
        self._poll_flight.claim(self._poll_worker())

    def _apply_status(self, result) -> None:
        if getattr(result, "ok", False) is False:
            # A daemon blip mid-load is not a deploy failure; keep polling.
            self.query_one("#deploy-status", Static).update(f"{result.code}: {result.message}")
            return
        state: ServingState = result.value
        self.serving = state
        # log_path must be re-read from /status *after* /serve: it is new per
        # launch, and tailing it earlier reads the previous run's log.
        # Once the server has ended, no line end will follow: show the rest too.
        ended = self._spawned and not state.running
        path = state.log_path or (self.tail.path if ended and self.tail else None)
        self.tail = logtail.advance(self.tail, path, final=ended)
        if self.tail is not None:
            # The log is read from disk here, not through the daemon, so the key is hidden here too.
            shown = "\n".join(self.tail.lines[-TAIL_LINES:])
            self.query_one("#deploy-log", Static).update(mask_text(shown))
        self.query_one("#deploy-status", Static).update(progress_text(state, self._spawned))
        if state.running and state.healthy:
            self._finish(True)
        elif self._spawned and not state.running:
            self._finish(False)

    def _finish(self, ok: bool) -> None:
        self.state = STATE_DONE if ok else STATE_FAILED
        if self._timer is not None:
            self._timer.stop()
            self._timer = None
        self.query_one(ProgressBar).display = False
        if ok:
            self.dismiss(True)

    # -------- events --------
    def on_worker_state_changed(self, event: Worker.StateChanged) -> None:
        group = event.worker.group
        if group not in (PLAN, SERVE, POLL):
            return
        if event.state in (WorkerState.ERROR, WorkerState.CANCELLED):
            if group == SERVE:
                self._serve_flight.release()
            if group == POLL:
                self._poll_flight.release()
            return
        if event.state is not WorkerState.SUCCESS:
            return
        if group == PLAN:
            self._show_plan(event.worker.result)
        elif group == SERVE:
            self._serve_flight.release()
            self._serve_started(event.worker.result)
        else:
            self._poll_flight.release()
            self._apply_status(event.worker.result)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "deploy-confirm":
            self.confirm()
        else:
            self.action_cancel()

    def action_cancel(self) -> None:
        """Cancelling before Confirm leaks nothing — no child was spawned. After
        Confirm it only closes the window: the load continues, as it must."""
        if self._timer is not None:
            self._timer.stop()
            self._timer = None
        self.dismiss(self.state is STATE_DONE)
