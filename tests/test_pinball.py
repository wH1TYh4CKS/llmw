"""The board as pure physics: layout, the flow of one lap, and the grid.

No Textual app is started here — `pinball.py` imports no widget on purpose, so
the whole machine is testable by feeding it events and ticking it.

What is pinned here is the shape of the metaphor, because that is what can
silently rot: the ball must keep descending through the pin field, the side bars
must be the only thing that sends it back up, and the centre chute must not open
until there is an answer to let out.
"""
from __future__ import annotations

from llmw.agent import loop
from llmw.agent.loop import Event
from llmw.tui import pinball as P

TOOLS = ("bash", "read_file", "grep", "list_dir")


def animator(*names: str, task: str = "count things") -> P.Animator:
    anim = P.Animator()
    anim.consume(Event(loop.CYCLE_BEGIN, {"task": task, "tools": names or TOOLS, "max_steps": 6}))
    return anim


def tick(anim: P.Animator, frames: int) -> P.Pose:
    pose = anim.pose
    for _ in range(frames):
        pose = anim.tick()
    return pose


def ball_of(pose: P.Pose) -> tuple[float, float]:
    """The ball position; a pose with no ball fails the test instead of passing None on."""
    assert pose.ball is not None, f"no ball in phase {pose.phase}"
    return pose.ball


def pin_named(anim: P.Animator, name: str) -> P.Pin:
    pin = P.find_pin(anim.pins, name)
    assert pin is not None, f"no pin named {name}"
    return pin


def run_until(anim: P.Animator, predicate, limit: int = 400) -> P.Pose:
    """Tick until the pose satisfies `predicate`, or fail loudly. A machine that
    stalls is the failure mode worth catching — the ball must always be going
    somewhere."""
    for _ in range(limit):
        pose = anim.tick()
        if predicate(pose):
            return pose
    raise AssertionError(f"never satisfied in {limit} frames; stuck in {anim.pose.phase}")


def in_phase(name: str):
    return lambda pose: pose.phase == name


# ---------- layout ----------
def test_every_tool_gets_a_pin():
    pins = P.layout(TOOLS)
    assert {p.name for p in pins if p.tool} == set(TOOLS)


def test_tools_are_spread_across_rows_and_columns():
    tools = [p for p in P.layout(TOOLS) if p.tool]
    assert len({p.y for p in tools}) == len(tools)      # one per row
    assert len({p.x for p in tools}) == len(tools)      # never stacked in a stripe


def test_decorative_pins_fill_the_rest():
    pins = P.layout(("bash",))
    assert sum(1 for p in pins if not p.tool) == len(pins) - 1


def test_no_tools_still_makes_a_board():
    assert all(not p.tool for p in P.layout(()))


def test_pins_stay_inside_the_walls():
    assert all(0 < p.x < P.BOARD_W - 1 for p in P.layout(TOOLS))


# ---------- cutscene ----------
def test_run_opens_with_the_question_not_the_ball():
    anim = animator(task="count the py files")
    pose = tick(anim, 3)
    assert pose.phase == P.CUTSCENE and pose.ball is None
    assert pose.cutscene and pose.cutscene in "count the py files"


def test_question_is_drawn_in_until_the_ball_drops():
    anim = animator(task="count the py files")
    first = tick(anim, 2).cutscene
    later = tick(anim, 6).cutscene
    assert len(later) < len(first)
    pose = run_until(anim, in_phase(P.FLOW))
    assert pose.cutscene == "" and pose.ball is not None
    assert ball_of(pose)[1] < 3            # entered at the top


# ---------- the fall ----------
def test_ball_descends_through_the_field():
    anim = animator()
    start = ball_of(run_until(anim, in_phase(P.FLOW)))[1]
    assert ball_of(tick(anim, 12))[1] > start


def test_ball_never_gets_trapped_in_the_pins():
    """The bug this replaces: a pin that hops the ball harder than gravity pulls
    it turns the field into a cage and the run never reaches the bars."""
    anim = animator()
    pose = run_until(anim, lambda p: p.phase == P.KICK)
    assert pose.lap == 2


def test_ball_stays_inside_the_walls():
    anim = animator()
    for _ in range(200):
        pose = anim.tick()
        if pose.ball:
            assert 0 < pose.ball[0] < P.BOARD_W - 1


def test_grazing_a_pin_deflects_sideways_and_keeps_it_falling():
    anim = animator()
    run_until(anim, in_phase(P.FLOW))
    for _ in range(200):
        before = ball_of(anim.pose)
        pose = anim.tick()
        if pose.ding:
            assert ball_of(pose)[1] >= before[1]        # still heading down
            assert abs(anim._vx) > 0                # and pushed off-centre
            return
    raise AssertionError("ball never touched a pin")


def test_trail_follows_the_ball():
    anim = animator()
    run_until(anim, in_phase(P.FLOW))
    pose = tick(anim, 5)
    assert 0 < len(pose.trail) <= P.TRAIL_LEN
    assert pose.trail[0] != pose.ball


# ---------- the bars: one lap per loop step ----------
def test_bars_fire_when_the_loop_is_not_done():
    anim = animator()
    pose = run_until(anim, in_phase(P.KICK))
    assert pose.kicker in ("left", "right")
    assert anim._vy < 0                              # going back up


def test_the_kicked_ball_actually_rises():
    anim = animator()
    pose = run_until(anim, in_phase(P.KICK))
    top = ball_of(pose)[1]
    assert ball_of(tick(anim, 4))[1] < top


def test_each_lap_is_counted():
    anim = animator()
    run_until(anim, lambda p: p.lap == 3)


def test_bars_go_quiet_once_the_answer_exists():
    anim = animator()
    run_until(anim, in_phase(P.FLOW))
    anim.consume(Event(loop.FINAL, {"answer": "42", "steps": 1}))
    pose = run_until(anim, in_phase(P.DONE))
    assert pose.tray == "42"


# ---------- tools ----------
def test_dispatch_steers_the_ball_onto_that_pin():
    anim = animator()
    run_until(anim, in_phase(P.FLOW))
    anim.consume(Event(loop.TOOL_DISPATCHED, {"name": "grep"}))
    pose = run_until(anim, in_phase(P.SEEK))
    assert pose.tool == "grep"
    pose = run_until(anim, in_phase(P.HOLD))
    pin = pin_named(anim, "grep")
    assert abs(ball_of(pose)[0] - pin.x) <= 2 and abs(ball_of(pose)[1] - pin.y) <= 2


def test_ball_stays_on_the_pin_while_the_tool_runs():
    anim = animator()
    run_until(anim, in_phase(P.FLOW))
    anim.consume(Event(loop.TOOL_DISPATCHED, {"name": "grep"}))
    run_until(anim, in_phase(P.HOLD))
    pin = pin_named(anim, "grep")
    for _ in range(60):                       # a slow tool: no result event yet
        pose = anim.tick()
        assert pose.phase == P.HOLD and round(ball_of(pose)[0]) == pin.x


def test_result_glows_the_pin_captions_it_and_releases_the_ball():
    anim = animator()
    run_until(anim, in_phase(P.FLOW))
    anim.consume(Event(loop.TOOL_DISPATCHED, {"name": "grep"}))
    run_until(anim, in_phase(P.HOLD))
    anim.consume(Event(loop.TOOL_RESULT, {"name": "grep", "ok": True, "content": "a\n b   c"}))
    pose = run_until(anim, in_phase(P.FLOW))
    assert pose.glow["grep"] == P.OK and pose.caption == "a b c"


def test_failed_tool_glows_error():
    anim = animator()
    run_until(anim, in_phase(P.FLOW))
    anim.consume(Event(loop.TOOL_DISPATCHED, {"name": "bash"}))
    run_until(anim, in_phase(P.HOLD))
    anim.consume(Event(loop.TOOL_RESULT, {"name": "bash", "ok": False, "content": "error: refused"}))
    assert run_until(anim, in_phase(P.FLOW)).glow["bash"] == P.ERR


def test_an_outcome_outlives_a_graze():
    anim = animator()
    run_until(anim, in_phase(P.FLOW))
    anim.consume(Event(loop.TOOL_DISPATCHED, {"name": "grep"}))
    run_until(anim, in_phase(P.HOLD))
    anim.consume(Event(loop.TOOL_RESULT, {"name": "grep", "ok": True, "content": "hit"}))
    run_until(anim, in_phase(P.FLOW))
    assert tick(anim, 40).glow.get("grep") == P.OK       # graze flashes fade, results do not


def test_unknown_tool_name_does_not_derail_the_ball():
    anim = animator()
    run_until(anim, in_phase(P.FLOW))
    anim.consume(Event(loop.TOOL_DISPATCHED, {"name": "teleport"}))
    pose = tick(anim, 5)
    assert pose.ball is not None and pose.tool == "teleport"


def test_events_queue_so_a_fast_tool_still_animates():
    anim = animator()
    run_until(anim, in_phase(P.FLOW))
    anim.consume(Event(loop.TOOL_DISPATCHED, {"name": "grep"}))
    anim.consume(Event(loop.TOOL_RESULT, {"name": "grep", "ok": True, "content": "instant"}))
    run_until(anim, in_phase(P.HOLD))                    # the result did not skip the trip


def test_step_event_updates_the_counter():
    anim = animator()
    anim.consume(Event(loop.STEP, {"step": 3, "max_steps": 12}))
    pose = run_until(anim, lambda p: p.step == 3)
    assert pose.max_steps == 12


# ---------- the way out ----------
def test_final_opens_the_gate_and_flows_out_the_middle():
    anim = animator()
    run_until(anim, in_phase(P.FLOW))
    anim.consume(Event(loop.FINAL, {"answer": "6 files", "steps": 2}))
    pose = run_until(anim, in_phase(P.OUTFLOW))
    assert pose.gate_open
    centred = run_until(anim, lambda p: p.ball is None or p.ball[1] > P.CHUTE_Y)
    if centred.ball:
        assert abs(centred.ball[0] - P.BOARD_W / 2) <= P.CHUTE_HALF
    done = run_until(anim, in_phase(P.DONE))
    assert done.ball is None and done.tray == "6 files"


def test_error_also_flows_out():
    anim = animator()
    run_until(anim, in_phase(P.FLOW))
    anim.consume(Event(loop.ERROR, {"message": "data plane down"}))
    assert run_until(anim, in_phase(P.DONE)).tray == "data plane down"


def test_a_run_with_no_tools_is_a_single_clean_drop():
    anim = animator()
    anim.consume(Event(loop.FINAL, {"answer": "42", "steps": 1}))
    pose = run_until(anim, in_phase(P.DONE))
    assert pose.lap == 1                      # the bars never had to fire


# ---------- rendering ----------
def test_grid_dimensions_are_exact():
    anim = animator()
    lines = P.to_text(anim.pose, anim.pins).splitlines()
    assert len(lines) == P.BOARD_H and {len(l) for l in lines} == {P.BOARD_W}


def test_grid_has_walls_bars_and_a_closed_gate():
    anim = animator()
    text = P.to_text(anim.pose, anim.pins).splitlines()
    assert all(line[0] == P.WALL and line[-1] == P.WALL for line in text)
    assert P.KICKER in text[P.KICKER_Y]
    assert P.GATE in text[P.GATE_Y]


def test_gate_disappears_when_the_answer_arrives():
    anim = animator()
    run_until(anim, in_phase(P.FLOW))
    anim.consume(Event(loop.FINAL, {"answer": "42", "steps": 1}))
    pose = run_until(anim, in_phase(P.OUTFLOW))
    assert P.GATE not in P.to_text(pose, anim.pins).splitlines()[P.GATE_Y]


def test_fired_bar_is_drawn_differently():
    anim = animator()
    pose = run_until(anim, in_phase(P.KICK))
    assert P.KICKER_FIRED in P.to_text(pose, anim.pins).splitlines()[P.KICKER_Y]


def test_grid_shows_ball_pins_and_labels():
    anim = animator()
    text = P.to_text(run_until(anim, in_phase(P.FLOW)), anim.pins)
    assert P.BALL in text and P.TOOL_PIN in text and P.DEAD_PIN in text
    assert "grep" in text


def test_cutscene_text_is_on_the_board():
    anim = animator(task="count the py files")
    assert "count" in P.to_text(tick(anim, 2), anim.pins)


def test_caption_is_drawn_near_the_pin():
    anim = animator()
    run_until(anim, in_phase(P.FLOW))
    anim.consume(Event(loop.TOOL_DISPATCHED, {"name": "grep"}))
    run_until(anim, in_phase(P.HOLD))
    anim.consume(Event(loop.TOOL_RESULT, {"name": "grep", "ok": True, "content": "42 matches"}))
    pose = run_until(anim, lambda p: p.caption == "42 matches")
    pin = pin_named(anim, "grep")
    assert "42 matches" in P.to_text(pose, anim.pins).splitlines()[pin.y - 1]


def test_shorten_truncates_long_results():
    assert P.shorten("x" * 80).endswith("…") and len(P.shorten("x" * 80)) == P.CAPTION_CHARS
