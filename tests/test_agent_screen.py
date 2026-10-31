"""AGENT screen under the pilot: the loop is stubbed, no model is contacted.

What is pinned here is the wiring, not the animation (that lives in
`test_pinball.py`): events published from a worker thread must reach the board,
the transcript and the tray, and a run that fails must not leave the screen
claiming it is still running.
"""
from __future__ import annotations

import asyncio

import pytest
from rich.text import Text
from textual.app import App
from textual.widgets import Input, RichLog, Static

from llmw.agent import loop
from llmw.agent.loop import Event, RunResult
from llmw.tui import pinball as P
from llmw.tui.pinball import Pose
from llmw.tui.screens.agent import ROLE_STYLE, AgentScreen, header_text, paint

asyncio_test = pytest.mark.asyncio


class Host(App):
    def __init__(self, screen):
        super().__init__()
        self._screen = screen

    def on_mount(self):
        self.push_screen(self._screen)


def scripted_runner(*events: Event, answer: str = "42"):
    """Stands in for `loop.run`: publishes a canned event stream, returns."""

    def run(task, registry, publish=None, cfg=None, **kwargs):
        for event in events:
            publish(event)
        return RunResult(answer, 1, loop.STOP_FINAL, ())

    return run


async def settle(pilot, times: int = 12):
    for _ in range(times):
        await pilot.pause()


async def pump(pilot, screen, frames: int = 40):
    """Drive the drain by hand.

    The screen advances on a 0.08 s timer, and the pilot does not make wall
    clock time pass — waiting on the real timer would make these tests both
    slow and flaky. Calling `frame()` is exactly what the timer calls.
    """
    for _ in range(frames):
        # A real yield, not just a pilot pause: the run happens on a thread
        # worker, and the drain has nothing to pull until that thread has been
        # scheduled at least once.
        await asyncio.sleep(0.005)
        await pilot.pause()
        screen.frame()
    await pilot.pause()


def board_text(screen) -> str:
    return str(screen.query_one("#board", Static).render())


# ---------- pure formatters ----------
def test_paint_wraps_cells_in_markup():
    pins = P.layout(("bash",))
    markup = paint(Pose(ball=(5.0, 5.0)), pins)
    assert f"[{ROLE_STYLE[P.BALLR]}]{P.BALL}[/]" in markup
    assert markup.count("\n") == P.BOARD_H - 1


def test_paint_colours_a_failed_pin_differently():
    pins = P.layout(("bash",))
    ok = paint(Pose(glow={"bash": P.OK}), pins)
    err = paint(Pose(glow={"bash": P.ERR}), pins)
    assert ROLE_STYLE[P.OK] in ok and ROLE_STYLE[P.ERR] in err
    assert ROLE_STYLE[P.ERR] not in ok


def test_every_role_the_board_can_emit_has_a_colour():
    """A role with no entry paints as bare text — invisible drift, not a crash."""
    anim = P.Animator()
    anim.consume(Event(loop.CYCLE_BEGIN, {"task": "t", "tools": ("bash",), "max_steps": 4}))
    roles = set()
    for _ in range(120):
        pose = anim.tick()
        roles |= {role for _char, role in P.cells(pose, anim.pins).values() if role}
    assert roles <= set(ROLE_STYLE)


def test_header_shows_cycle_step_lap_and_phase():
    pose = Pose(cycle=1, step=2, max_steps=12, lap=3, tool="grep", phase=P.HOLD)
    assert header_text(pose, "tool running") == "cycle 1 · step 2/12 · lap 3 · grep · tool running"


def test_header_before_a_run():
    assert header_text(Pose(), "waiting") == "idle · waiting"


# ---------- wiring ----------
@asyncio_test
async def test_events_reach_board_transcript_and_tray(tmp_path):
    events = (
        Event(loop.CYCLE_BEGIN, {"task": "t", "tools": ("bash", "grep"), "max_steps": 12}),
        Event(loop.STEP, {"step": 1, "max_steps": 12}),
        Event(loop.TOOL_DISPATCHED, {"name": "grep", "arguments": {"pattern": "x"}}),
        Event(loop.TOOL_RESULT, {"name": "grep", "ok": True, "content": "one hit"}),
        Event(loop.FINAL, {"answer": "42", "steps": 2}),
    )
    screen = AgentScreen(task="count things", root=str(tmp_path),
                         runner=scripted_runner(*events))
    async with Host(screen).run_test() as pilot:
        await pump(pilot, screen, 120)
        assert "grep" in board_text(screen)
        log = screen.query_one("#transcript", RichLog)
        written = "\n".join(str(line) for line in log.lines)
        assert "grep" in written and "42" in written
        assert screen.animator.pose.cycle == 1


@asyncio_test
async def test_error_event_frees_the_screen_for_another_task(tmp_path):
    screen = AgentScreen(task="boom", root=str(tmp_path),
                         runner=scripted_runner(Event(loop.ERROR, {"message": "down"})))
    async with Host(screen).run_test() as pilot:
        await pump(pilot, screen, 30)
        assert screen._busy is False


@asyncio_test
async def test_prompt_input_appears_only_without_a_task(tmp_path):
    screen = AgentScreen(root=str(tmp_path), runner=scripted_runner())
    async with Host(screen).run_test() as pilot:
        await settle(pilot, 4)
        assert screen.query(Input)
    screen = AgentScreen(task="preset", root=str(tmp_path), runner=scripted_runner())
    async with Host(screen).run_test() as pilot:
        await settle(pilot, 4)
        assert not screen.query(Input)


@asyncio_test
async def test_submitting_a_prompt_starts_a_run(tmp_path):
    screen = AgentScreen(root=str(tmp_path),
                         runner=scripted_runner(Event(loop.FINAL, {"answer": "done", "steps": 1})))
    async with Host(screen).run_test() as pilot:
        await settle(pilot, 4)
        screen.query_one(Input).value = "what is here"
        await pilot.press("enter")
        await pump(pilot, screen, 80)
        assert screen.animator.pose.tray == "done"
        assert "done" in str(screen.query_one("#tray", Static).render())


@asyncio_test
async def test_board_paints_every_frame_before_any_run(tmp_path):
    screen = AgentScreen(root=str(tmp_path), runner=scripted_runner())
    async with Host(screen).run_test() as pilot:
        await pump(pilot, screen, 3)
        board = board_text(screen)
        assert P.TOOL_PIN in board and P.KICKER in board


# ---------- markup safety ----------
# The freeze this guards against: tool output is rendered through Rich markup,
# a MarkupError inside a timer callback kills the timer, and the board stops
# moving while the run carries on underneath. Frozen UI, no error anywhere.
HOSTILE = ("list[dict[str, Any]]", "see [/] end", "[bold red]x", "trailing [")


@pytest.mark.parametrize("text", HOSTILE)
def test_painted_board_survives_tool_text_in_a_caption(text):
    pins = P.layout(("bash", "grep"))
    pose = Pose(ball=(5.0, 5.0), caption=text, caption_at=(14, 11))
    markup = paint(pose, pins)
    Text.from_markup(markup)          # raises MarkupError if a cell leaked a tag


@pytest.mark.parametrize("text", HOSTILE)
@asyncio_test
async def test_tray_renders_answers_full_of_brackets(tmp_path, text):
    screen = AgentScreen(task="t", root=str(tmp_path),
                         runner=scripted_runner(Event(loop.FINAL, {"answer": text, "steps": 1})))
    async with Host(screen).run_test() as pilot:
        await pump(pilot, screen, 60)
        tray = screen.query_one("#tray", Static)
        assert text in str(tray.render())


@asyncio_test
async def test_one_bad_frame_does_not_stop_the_clock(tmp_path, monkeypatch):
    screen = AgentScreen(task="t", root=str(tmp_path), runner=scripted_runner())
    async with Host(screen).run_test() as pilot:
        await pump(pilot, screen, 2)
        boom = {"left": 1}

        real = screen.animator.tick

        def explode():
            if boom["left"]:
                boom["left"] -= 1
                raise RuntimeError("bad frame")
            return real()

        monkeypatch.setattr(screen.animator, "tick", explode)
        screen.frame()                       # must not propagate
        monkeypatch.undo()
        before = screen.animator.pose
        screen.frame()
        assert screen.animator.pose is not before      # still ticking
