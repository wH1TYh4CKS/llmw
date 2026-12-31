"""AGENT — the pinball machine on the left, the truth on the right.

Two renderers, one run. The board is a metaphor and lags by a few frames; the
transcript is the literal event stream. Watching them disagree is the lesson:
the fun picture is a *rendering* of the loop, never the loop itself.

Threading shape follows the rest of this package — a thread worker does the
blocking work and never touches a widget; the screen pulls from a
`queue.Queue` on a timer, exactly like telemetry pulls from the daemon.
"""
from __future__ import annotations

import queue
from collections.abc import Callable
from typing import Any

from rich.markup import escape
from textual import work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import Screen
from textual.widgets import Input, RichLog, Static

from llmw.agent import loop
from llmw.agent.builtins import default_registry
from llmw.agent.console import format_event
from llmw.agent.loop import Event, LoopConfig
from llmw.tui import pinball
from llmw.tui.pinball import Animator, Pin, Pose

TICK_S = 0.08
AGENT_GROUP = "agent"
DRAIN_PER_TICK = 8

# Arcade palette on the manager UI's lilac ground: the cabinet is allowed to be
# loud, the chrome around it is not.
ROLE_STYLE = {
    pinball.FRAME: "#3a3346",
    pinball.CHUTER: "#5d4e7d",
    pinball.DEAD: "#4a4356",
    pinball.TOOL: "#29adff",
    pinball.LABEL: "#6b6479",
    pinball.ACTIVE: "#ffa300",
    pinball.OK: "bold #00e436",
    pinball.ERR: "bold #ff004d",
    pinball.DING: "#ff77a8",
    pinball.KICKR: "#8d7cae",
    pinball.FIRE: "bold #ffec27",
    pinball.CAPTION: "#9a92ab",
    pinball.TEXT: "#ffec27",
    pinball.TRAILR: "#7a6f93",
    pinball.BALLR: "bold #fff1e8",
}

LEGEND = "ball = control · pins = tools · bars = another step · chute = answer"


def paint(pose: Pose, pins: tuple[Pin, ...], width: int = pinball.BOARD_W,
          height: int = pinball.BOARD_H) -> str:
    """Board cells → Rich markup. Colour is applied here and nowhere else, so
    `pinball.py` stays a pure description and the theme lives in one dict.

    Every cell character is escaped. Captions on this board are *tool output* —
    a grep hit like `list[dict[str, Any]]` or a stray `[/]` would otherwise be
    parsed as markup, and a MarkupError in a timer callback does not show up as
    an error: the screen simply stops moving.
    """
    grid = pinball.cells(pose, pins, width, height)
    lines: list[str] = []
    for y in range(height):
        parts: list[str] = []
        for x in range(width):
            char, role = grid.get((x, y), (" ", ""))
            safe = escape(char)
            style = ROLE_STYLE.get(role)
            parts.append(f"[{style}]{safe}[/]" if style else safe)
        lines.append("".join(parts))
    return "\n".join(lines)


def header_text(pose: Pose, phase_label: str) -> str:
    """`lap` is the ball's trip count, `step` is the loop's. They usually differ
    — the bars kick the ball back up whenever it reaches the bottom mid-run —
    and seeing both is how the metaphor stays honest."""
    cycle = f"cycle {pose.cycle}" if pose.cycle else "idle"
    step = f" · step {pose.step}/{pose.max_steps}" if pose.step else ""
    lap = f" · lap {pose.lap}" if pose.lap else ""
    tool = f" · {pose.tool}" if pose.tool else ""
    return f"{cycle}{step}{lap}{tool} · {phase_label}"


PHASE_LABEL = {
    pinball.CUTSCENE: "loading the question",
    pinball.FLOW: "falling through the field",
    pinball.SEEK: "reaching for a tool",
    pinball.HOLD: "tool running",
    pinball.KICK: "kicked back up — another step",
    pinball.OUTFLOW: "flowing out",
    pinball.DONE: "done",
}


class AgentScreen(Screen):
    """One run at a time. `task=None` asks for one; `--pinball` passes it in."""

    BINDINGS = [
        Binding("escape", "leave", "back"),
        Binding("ctrl+c", "leave", "quit", show=False),
    ]

    CSS = """
    AgentScreen { layout: vertical; }
    #head { height: 1; padding: 0 1; color: $accent; }
    #body { height: 1fr; }
    #board-pane { width: 50; border-right: solid $panel; }
    #board { height: 1fr; padding: 0 1; }
    #legend { height: 1; padding: 0 1; color: $text-muted; }
    #transcript { width: 1fr; padding: 0 1; }
    #tray { height: auto; max-height: 8; border-top: solid $panel; padding: 0 1; }
    #ask { dock: bottom; }
    """

    def __init__(self, task: str | None = None, root: str | None = None,
                 cfg: LoopConfig | None = None,
                 runner: Callable[..., Any] | None = None) -> None:
        super().__init__()
        # Not `self.task`: Textual's MessagePump exposes `task` as a read-only
        # property for its own message loop, and assigning it raises. Same
        # family of trap as `App.workers` and `MessagePump.log` elsewhere here.
        self.prompt = task
        self.cfg = cfg or LoopConfig()
        self.registry, self.workspace = default_registry(root)
        self.events: queue.Queue[Event] = queue.Queue()
        self.animator = Animator(self.registry.names())
        self._runner = runner or loop.run
        # Not `self._running`: Textual's MessagePump uses that name for its own
        # message-loop flag, and setting it here silently tells the framework
        # the screen's pump is alive when it is not. Third name in this package
        # that Textual already owns — check before adding a fourth.
        self._busy = False

    # ---------- layout ----------
    def compose(self) -> ComposeResult:
        yield Static(id="head")
        with Horizontal(id="body"):
            with Vertical(id="board-pane"):
                yield Static(id="board")
                yield Static(LEGEND, id="legend")
            yield RichLog(id="transcript", wrap=True, markup=False, max_lines=500)
        # markup=False: the tray holds the model's answer verbatim, and answers
        # about code are full of brackets.
        yield Static("", id="tray", markup=False)
        if self.prompt is None:
            yield Input(placeholder="ask the agent…", id="ask")

    def on_mount(self) -> None:
        self.query_one("#tray", Static).update(f"workspace {self.workspace.root}")
        self.set_interval(TICK_S, self.frame)
        if self.prompt:
            self.start(self.prompt)
        else:
            self.query_one("#ask", Input).focus()

    # ---------- input ----------
    def on_input_submitted(self, event: Input.Submitted) -> None:
        task = event.value.strip()
        if not task or self._busy:
            return
        event.input.value = ""
        self.start(task)

    def start(self, task: str) -> None:
        self._busy = True
        self.query_one("#transcript", RichLog).write(f"» {task}")
        self.query_one("#tray", Static).update("running…")
        self._run_worker(task)

    def action_leave(self) -> None:
        self.app.pop_screen() if len(self.app.screen_stack) > 1 else self.app.exit()

    # ---------- worker ----------
    @work(thread=True, group=AGENT_GROUP)
    def _run_worker(self, task: str):
        """Blocking: HTTP plus subprocesses. Publishes into the queue and
        touches no widget — the drain below is the only thing that does."""
        return self._runner(task, self.registry, publish=self.events.put, cfg=self.cfg)

    # ---------- the drain ----------
    def frame(self) -> None:
        """Pull whatever arrived, advance one frame, repaint.

        Wrapped: a timer callback that raises is never seen again, so a single
        bad frame would freeze the board permanently while the run carried on
        underneath. Losing one frame is the correct cost.
        """
        try:
            self._frame()
        except Exception as exc:  # noqa: BLE001 — a render fault must not stop the clock
            self.app.log.warning(f"agent.frame skipped: {type(exc).__name__}: {exc}")

    def _frame(self) -> None:
        """One frame. Bounded drain per tick so a burst of tool results cannot
        stall the UI thread."""
        for _ in range(DRAIN_PER_TICK):
            try:
                event = self.events.get_nowait()
            except queue.Empty:
                break
            self.animator.consume(event)
            self.show_event(event)
        pose = self.animator.tick()
        self.query_one("#board", Static).update(paint(pose, self.animator.pins))
        self.query_one("#head", Static).update(
            header_text(pose, PHASE_LABEL.get(pose.phase, pose.phase)))
        if pose.tray:
            self.query_one("#tray", Static).update(pose.tray)

    def show_event(self, event: Event) -> None:
        """The right-hand panel is the literal truth, including the answer."""
        log = self.query_one("#transcript", RichLog)
        line = format_event(event)
        if line:
            log.write(line)
        if event.kind == loop.FINAL:
            log.write(f"\n{event.data.get('answer', '')}\n")
            self._busy = False
        elif event.kind == loop.ERROR:
            self._busy = False
