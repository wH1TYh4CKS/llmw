"""QUIT — stop the model, prove the VRAM came back, then leave.

Fail closed. vLLM and llama.cpp are spawned `start_new_session=True`, so they
survive the daemon; `llmw down` swallows stop failures entirely. Copying that
shape here would strand 90 GB of VRAM with the control plane gone and no API
left to stop it. If the stop fails, QUIT aborts and says so — it does not exit.

Two exits, and the difference is deliberate:
  q  stop the model, leave the daemon serving the LAN
  Q  the above, then shut the daemon down as well
The daemon binds 0.0.0.0 and serves the Windows client bundle, so cutting it
off is not a side effect a local UI action gets to have silently.
"""
from __future__ import annotations

from textual import work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Static
from textual.worker import Worker, WorkerState

from llmw.tui import glue
from llmw.tui.models import Baseline, ServingState

STOP = "quit-stop"
VERIFY = "quit-verify"
DAEMON = "quit-daemon"
VERIFY_ATTEMPTS = 5
VERIFY_INTERVAL = 1.0


def confirm_text(serving: ServingState | None, full: bool) -> str:
    """Name what dies. A confirm that says "are you sure?" teaches nothing."""
    lines = []
    if serving is not None and serving.running and serving.repo:
        lines.append(f"stop {serving.repo} (pid {serving.pid}) on :{serving.port}")
    else:
        lines.append("nothing is serving — nothing to stop")
    if full:
        lines.append("and shut down the admin daemon: LAN clients lose the API")
    else:
        lines.append("the admin daemon keeps running for LAN clients")
    return "\n".join(lines)


def verify_text(released: bool, attempts: int) -> str:
    if released:
        return f"VRAM released (verified in {attempts} check{'s' if attempts != 1 else ''})"
    return f"VRAM still held after {attempts} checks — see the dashboard"


class QuitScreen(ModalScreen[None]):
    """Owns the whole shutdown sequence so no half-state can leak into the app."""

    BINDINGS = [Binding("escape", "cancel", "cancel")]
    DEFAULT_CSS = """
    QuitScreen { align: center middle; }
    #quit-box { width: 70%; height: auto; border: round $error 60%; background: $surface; padding: 1; }
    #quit-status { padding: 0 1; height: auto; }
    """

    def __init__(self, *, serving: ServingState | None, baseline: Baseline | None,
                 stop_fn, snapshot_fn, shutdown_fn, full: bool = False,
                 exit_after: bool = True) -> None:
        super().__init__()
        self.serving = serving
        self.baseline = baseline
        self._stop_fn = stop_fn
        self._snapshot_fn = snapshot_fn
        self._shutdown_fn = shutdown_fn
        self.full = full
        # `s` (STOP) reuses this whole sequence but stays in the UI: the stop and
        # the VRAM verify are exactly the same operation, only the ending differs.
        self.exit_after = exit_after
        self.attempts = 0
        self.released = False
        self.failed = False

    def compose(self) -> ComposeResult:
        with Vertical(id="quit-box"):
            yield Static(confirm_text(self.serving, self.full), id="quit-confirm")
            yield Static("", id="quit-status")
            with Horizontal():
                yield Button("Confirm", id="quit-confirm-button", variant="error")
                yield Button("Cancel", id="quit-cancel-button")

    # -------- stop --------
    @work(thread=True, group=STOP)
    def _stop_worker(self):
        return self._stop_fn()

    def confirm(self) -> None:
        self.query_one("#quit-confirm-button", Button).disabled = True
        self.query_one("#quit-status", Static).update("stopping…")
        self._stop_worker()

    def _stopped(self, result) -> None:
        if getattr(result, "ok", False) is False:
            # Fail closed: the model may still hold its VRAM and the daemon is
            # the only thing that can stop it. Stay in the UI.
            self.failed = True
            self.query_one("#quit-status", Static).update(
                f"stop failed ({result.code}: {result.message}) — NOT exiting; the model may still hold VRAM"
            )
            self.query_one("#quit-cancel-button", Button).label = "Close"
            return
        self.query_one("#quit-status", Static).update("stopped — verifying VRAM…")
        self._verify_worker()

    # -------- verify --------
    @work(thread=True, group=VERIFY)
    def _verify_worker(self):
        """Poll /gpu until the baseline is met. Runs before any daemon
        shutdown, always: /gpu needs the daemon, so the reverse order could
        never report anything."""
        import time

        for _ in range(VERIFY_ATTEMPTS):
            self.attempts += 1
            result = self._snapshot_fn()
            if getattr(result, "ok", False) and self.baseline is not None:
                if glue.released(result.value, self.baseline):
                    return True
            time.sleep(VERIFY_INTERVAL)
        return False

    def _verified(self, released: bool) -> None:
        self.released = bool(released)
        self.query_one("#quit-status", Static).update(verify_text(self.released, self.attempts))
        if self.full:
            self._daemon_worker()
        else:
            self._leave()

    # -------- daemon --------
    @work(thread=True, group=DAEMON)
    def _daemon_worker(self):
        return self._shutdown_fn()

    def _daemon_done(self, outcome) -> None:
        message = (outcome or {}).get("message", "")
        self.query_one("#quit-status", Static).update(f"{verify_text(self.released, self.attempts)}\n{message}")
        self._leave(message)

    def _leave(self, extra: str = "") -> None:
        summary = verify_text(self.released, self.attempts)
        if not self.exit_after:
            self.query_one("#quit-status", Static).update(summary)
            self.dismiss(None)
            return
        self.app.exit(0, message="\n".join(x for x in (summary, extra) if x))

    # -------- events --------
    def on_worker_state_changed(self, event: Worker.StateChanged) -> None:
        group = event.worker.group
        if group not in (STOP, VERIFY, DAEMON):
            return
        if event.state in (WorkerState.ERROR, WorkerState.CANCELLED):
            self.failed = True
            self.query_one("#quit-status", Static).update(f"{group} worker failed — NOT exiting")
            return
        if event.state is not WorkerState.SUCCESS:
            return
        if group == STOP:
            self._stopped(event.worker.result)
        elif group == VERIFY:
            self._verified(event.worker.result)
        else:
            self._daemon_done(event.worker.result)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "quit-confirm-button":
            self.confirm()
        else:
            self.action_cancel()

    def action_cancel(self) -> None:
        self.dismiss(None)
