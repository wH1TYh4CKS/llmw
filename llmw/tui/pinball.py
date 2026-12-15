"""The pinball board: pure physics, no Textual.

The loop publishes events; this module turns them into a ball with velocity.
Nothing here imports a widget, so the whole animation is testable the same way
the dashboard formatters are — feed it events, tick it, read the grid.

The machine is read top to bottom, like a river:

    cutscene  the task text is drawn into the ball at the plunger
    drop      the ball enters the playfield
    flow      it falls, grazing pins — every pin it touches is a tool firing
    kick      the side bars slam it back up: the loop is not done yet
    outflow   the centre chute opens and it runs out the bottom
    tray      the answer

One lap of the machine is one cycle of the agent loop. The ball never teleports
and never stops falling on its own; if it goes back up, something kicked it, and
that something is the loop deciding to run another step. A run that calls no
tools is a single clean drop straight out the middle, which is the honest
picture of what happened.
"""
from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass, field, replace

from llmw.agent import loop

BOARD_W = 48
BOARD_H = 24

# Playfield geometry.
PIN_ROWS = (5, 8, 11, 14)
ROW_SLOTS = 5
SLOT_STEP = 9
SLOT_X0 = 5
ROW_OFFSET = 4

LAUNCH_Y = 1.0
KICK_Y = 17.0            # below this line the side bars can reach the ball
KICKER_Y = 18
CHUTE_Y = 19             # centre chute walls start here
CHUTE_HALF = 3
GATE_Y = 19

# Physics. Cells are about twice as tall as they are wide, so vertical numbers
# look small next to horizontal ones on purpose.
GRAVITY = 0.14
MAX_VY = 1.10
MAX_VX = 0.90
WALL_DAMP = 0.65
PIN_HOP = 0.22           # a pin *slows* the ball; it must not out-push gravity
PIN_SPREAD = 0.65        # sideways kick a pin gives the ball
PIN_COOLDOWN = 3         # frames before the same pin may be hit again
DRAG = 0.985
SEEK_ACCEL = 0.16        # the current that pulls the ball onto a called tool
CENTRE_PULL = 0.22       # the current in the outflow chute
KICK_VY = -1.35
KICK_VX = 0.30
HOLD_MIN_FRAMES = 6      # a tool that returns instantly still gets a visible bounce
FLASH_FRAMES = 10
CUTSCENE_FRAMES = 14
COLLIDE_R2 = 1.45 ** 2
CAPTURE_R2 = 2.60 ** 2   # the pin the loop actually called catches the ball wider

TRAIL_LEN = 3

# Glyphs — chunky on purpose, so the board reads as a machine and not as a
# diagram of one.
BALL = "●"
TRAIL = ("•", "·")
TOOL_PIN = "◉"
DEAD_PIN = "○"
WALL = "┃"
RAIL = "━"
KICKER = "▰"
KICKER_FIRED = "▲"
CHUTE = "┃"
GATE = "▬"

# Cell roles. The renderer maps these to colour; nothing here knows a hex code.
FRAME = "frame"
DEAD = "dead"
TOOL = "tool"
LABEL = "label"
ACTIVE = "active"
OK = "ok"
ERR = "err"
DING = "ding"
BALLR = "ball"
TRAILR = "trail"
KICKR = "kicker"
FIRE = "fire"
CHUTER = "chute"
CAPTION = "caption"
TEXT = "text"

CAPTION_CHARS = 24
CUTSCENE_CHARS = 34

# Phases.
CUTSCENE = "cutscene"
FLOW = "flow"
SEEK = "seek"
HOLD = "hold"
KICK = "kick"
OUTFLOW = "outflow"
DONE = "done"


@dataclass(frozen=True)
class Pin:
    """A fixed point on the board. `tool` pins are real registry entries; the
    others are scenery, and scenery is what makes the tools legible."""

    x: int
    y: int
    name: str = ""

    @property
    def tool(self) -> bool:
        return bool(self.name)


def slots(width: int = BOARD_W) -> tuple[tuple[int, int], ...]:
    """Every pin position, top row first, left to right."""
    out: list[tuple[int, int]] = []
    for row, y in enumerate(PIN_ROWS):
        offset = ROW_OFFSET if row % 2 else 0
        for j in range(ROW_SLOTS):
            x = SLOT_X0 + j * SLOT_STEP + offset
            if 1 < x < width - 2:
                out.append((x, y))
    return tuple(out)


def layout(tool_names: tuple[str, ...], width: int = BOARD_W) -> tuple[Pin, ...]:
    """Place the registry on the board, spread across rows rather than clustered
    in the first one, and fill what is left with hollow pins."""
    positions = slots(width)
    tools = tuple(tool_names)[: len(positions)]
    if not tools:
        return tuple(Pin(x, y) for x, y in positions)
    taken: dict[int, str] = {}
    total = len(positions)
    rows = max(1, total // ROW_SLOTS)
    for i, name in enumerate(tools):
        row = (i * rows) // len(tools)
        col = (i * 2 + 1) % ROW_SLOTS
        index = min(total - 1, row * ROW_SLOTS + col)
        while index in taken:            # two tools never share a slot
            index = (index + 1) % total
        taken[index] = name
    return tuple(Pin(x, y, taken.get(i, "")) for i, (x, y) in enumerate(positions))


def find_pin(pins: tuple[Pin, ...], name: str) -> Pin | None:
    for pin in pins:
        if pin.name == name:
            return pin
    return None


def shorten(text: str, limit: int = CAPTION_CHARS) -> str:
    flat = " ".join((text or "").split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


@dataclass(frozen=True)
class Pose:
    """One frame. Everything the renderer needs and nothing it does not."""

    ball: tuple[float, float] | None = None
    trail: tuple[tuple[float, float], ...] = ()
    phase: str = CUTSCENE
    glow: dict[str, str] = field(default_factory=dict)
    ding: tuple[tuple[int, int], ...] = ()
    caption: str = ""
    caption_at: tuple[int, int] | None = None
    cutscene: str = ""
    cycle: int = 0
    lap: int = 0
    step: int = 0
    max_steps: int = 0
    tray: str = ""
    tool: str = ""
    kicker: str = ""          # "", "left" or "right" — which bar just fired
    gate_open: bool = False

    @property
    def cell(self) -> tuple[int, int] | None:
        if self.ball is None:
            return None
        return round(self.ball[0]), round(self.ball[1])


class Animator:
    """Events in, poses out.

    Events are *queued*, never applied straight to the ball. A tool that returns
    in 3 ms would otherwise animate in zero frames, and the board would flicker
    instead of showing anything. Each phase plays its minimum number of frames
    and only then takes the next event, so the ball lags the truth by a few
    hundred milliseconds — the transcript panel beside it does not, which is the
    point of showing both.
    """

    def __init__(self, tool_names: tuple[str, ...] = (), width: int = BOARD_W,
                 height: int = BOARD_H, seed: int = 7) -> None:
        self.width = width
        self.height = height
        self.pins = layout(tool_names, width)
        self.queue: deque = deque()
        self.rng = random.Random(seed)      # seeded: the same run animates the same way
        self.pose = Pose(cutscene="", phase=CUTSCENE)
        self._frames = 0
        self._vx = 0.0
        self._vy = 0.0
        self._target: Pin | None = None
        self._cool = 0
        self._flash = 0
        self._task = ""
        self._finished = False              # the loop is done; stop kicking, open the gate

    # ---------- input ----------
    def consume(self, event: loop.Event) -> None:
        """Called from the queue drain. Cheap, never blocks."""
        if event.kind == loop.CYCLE_BEGIN:
            self.pins = layout(tuple(event.data.get("tools") or ()), self.width)
            self._task = str(event.data.get("task") or "")
            self._finished = False
            self.pose = replace(
                self.pose, cycle=self.pose.cycle + 1, lap=1, tray="", glow={}, ding=(),
                caption="", caption_at=None, gate_open=False, tool="",
                max_steps=event.data.get("max_steps", 0),
            )
            self._enter(CUTSCENE)
            return
        self.queue.append(event)

    # ---------- output ----------
    def tick(self) -> Pose:
        """Advance one frame and return the pose to draw."""
        self._frames += 1
        self._age_flash()
        getattr(self, f"_tick_{self.pose.phase}", self._tick_flow)()
        return self.pose

    def _age_flash(self) -> None:
        if not self._flash:
            return
        self._flash -= 1
        if not self._flash:
            self.pose = replace(self.pose, glow=self._decay(self.pose.glow), ding=())

    # ---------- phases ----------
    def _enter(self, phase: str) -> None:
        self._frames = 0
        self.pose = replace(self.pose, phase=phase)

    def _tick_cutscene(self) -> None:
        """The task is drawn into the ball a few characters at a time. Nothing
        moves yet: this is the machine loading the question."""
        head = shorten(self._task, CUTSCENE_CHARS)
        remaining = max(0, len(head) - int(self._frames * len(head) / CUTSCENE_FRAMES))
        text = head[:remaining]
        self.pose = replace(self.pose, cutscene=text, ball=None, trail=())
        if self._frames >= CUTSCENE_FRAMES:
            self._launch()

    def _launch(self) -> None:
        """Drop the ball into the playfield with a nudge, so it never falls in a
        dead straight line down the middle before it has done anything."""
        self._vx = self.rng.choice((-0.35, 0.35))
        self._vy = 0.25
        self.pose = replace(self.pose, cutscene="", ball=(self.width / 2, LAUNCH_Y), trail=())
        self._enter(FLOW)

    def _tick_flow(self) -> None:
        """Plain gravity. Pins deflect, walls bounce, the kickers wait below."""
        self._integrate()
        self._collide_pins()
        if self._reached_kick_zone():
            self._fire_kicker() if not self._finished else self._enter(OUTFLOW)
        self._next_event()

    def _tick_seek(self) -> None:
        """Same gravity, plus a current pulling toward the tool that was called.

        The ball is never placed on the pin — it is steered into it, so what you
        see is the loop *reaching* for a tool rather than a cut to it.
        """
        ball = self.pose.ball
        if self._target is None or ball is None:
            self._enter(FLOW)
            return
        self._vx += SEEK_ACCEL if self._target.x > ball[0] else -SEEK_ACCEL
        if ball[1] > self._target.y + 1:      # overshot: let the bars help
            self._vy += KICK_VY * 0.25
        self._integrate()
        if self._hit(self._target, CAPTURE_R2, aspect=1.4):
            self._enter(HOLD)
            return
        self._collide_pins(skip=self._target)
        if self._reached_kick_zone():
            self._fire_kicker()

    def _tick_hold(self) -> None:
        """Bounce on the pin for exactly as long as the tool actually runs.

        The queue being empty *is* "the tool is still running" — waiting on a
        flag the drain sets would deadlock, since draining is what this does.
        """
        pin = self._target
        if pin is None:
            self._enter(FLOW)
            return
        bob = -0.5 if self._frames % 2 else 0.0
        self._settle((float(pin.x), pin.y + bob))
        if self._frames >= HOLD_MIN_FRAMES and self.queue:
            self._next_event()

    def _tick_kick(self) -> None:
        """Rising. The bar fired because the loop asked for another step."""
        self._integrate()
        self._collide_pins()
        if self._vy >= 0:
            self.pose = replace(self.pose, kicker="")
            self._enter(FLOW)
        else:
            self._next_event()

    def _tick_outflow(self) -> None:
        """The gate is open. Steer to the centre and run out the bottom."""
        x, y = self.pose.ball or (self.width / 2, KICK_Y)
        centre = self.width / 2
        self._vx += CENTRE_PULL if centre > x else -CENTRE_PULL
        self._vx *= 0.6                       # the chute walls do not let it rattle
        self._integrate(bounce=False)
        if self.pose.ball and self.pose.ball[1] > self.height:
            self.pose = replace(self.pose, ball=None, trail=(), phase=DONE)

    def _tick_done(self) -> None:
        self._next_event()

    # ---------- physics ----------
    def _integrate(self, bounce: bool = True) -> None:
        """One step of gravity + drag, with the walls."""
        x, y = self.pose.ball or (self.width / 2, LAUNCH_Y)
        self._vy = min(MAX_VY, self._vy + GRAVITY)
        self._vx = max(-MAX_VX, min(MAX_VX, self._vx * DRAG))
        x += self._vx
        y += self._vy
        if bounce and (x <= 1.0 or x >= self.width - 2):
            x = max(1.0, min(self.width - 2.0, x))
            self._vx = -self._vx * WALL_DAMP
        self._settle((x, y))

    def _settle(self, ball: tuple[float, float]) -> None:
        """Move the ball and drag its trail along. The trail is what makes the
        motion read as flow rather than as a redrawn dot."""
        trail = (self.pose.ball, *self.pose.trail)[:TRAIL_LEN] if self.pose.ball else ()
        self.pose = replace(self.pose, ball=ball, trail=tuple(t for t in trail if t))

    def _hit(self, pin: Pin, r2: float = COLLIDE_R2, aspect: float = 2.0) -> bool:
        """Cells are about 2:1, so vertical distance counts double. The pin the
        loop actually called catches wider (`CAPTURE_R2`): a graze is a graze,
        but the tool the model asked for must not be missed by half a cell."""
        if self.pose.ball is None:
            return False
        dx = self.pose.ball[0] - pin.x
        dy = (self.pose.ball[1] - pin.y) * aspect
        return dx * dx + dy * dy <= r2

    def _collide_pins(self, skip: Pin | None = None) -> None:
        """Deflect off whatever the ball grazes. Decorative pins only ding; a
        tool pin lights up too, because touching a tool is the interesting event
        even when the model did not ask for it this step."""
        if self._cool:
            self._cool -= 1
            return
        for pin in self.pins:
            if pin is skip or not self._hit(pin):
                continue
            if self.pose.ball is None:
                return
            x, _y = self.pose.ball
            side = 1.0 if x >= pin.x else -1.0
            # A pin steers and slows; it never launches. The ball leaves *under*
            # the pin still moving down, or the field becomes a trap and the run
            # never reaches the bars.
            self._vx = side * (abs(self._vx) * 0.5 + PIN_SPREAD)
            self._vy = PIN_HOP
            self._settle((x + side * 0.9, pin.y + 0.7))
            self._cool = PIN_COOLDOWN
            self._ding(pin)
            return

    def _ding(self, pin: Pin) -> None:
        glow = dict(self.pose.glow)
        if pin.tool and glow.get(pin.name) not in (OK, ERR):
            glow[pin.name] = ACTIVE
        self.pose = replace(self.pose, glow=glow, ding=((pin.x, pin.y),))
        self._flash = max(self._flash, 4)

    def _reached_kick_zone(self) -> bool:
        return self.pose.ball is not None and self.pose.ball[1] >= KICK_Y

    def _fire_kicker(self) -> None:
        """The side bars. This is the loop, made visible: the ball reached the
        bottom without a final answer, so it goes back up for another pass."""
        if self.pose.ball is None:
            return
        x, _y = self.pose.ball
        side = "left" if x < self.width / 2 else "right"
        self._vy = KICK_VY
        self._vx = KICK_VX if side == "left" else -KICK_VX
        self.pose = replace(self.pose, kicker=side, lap=self.pose.lap + 1)
        self._settle((x, KICK_Y - 0.5))
        self._enter(KICK)

    # ---------- event → phase ----------
    def _next_event(self) -> None:
        if not self.queue:
            return
        event = self.queue.popleft()
        data = event.data
        if event.kind == loop.STEP:
            self.pose = replace(self.pose, step=data.get("step", 0),
                                max_steps=data.get("max_steps", self.pose.max_steps))
            return
        if event.kind == loop.TOOL_DISPATCHED:
            self._start_call(data.get("name", ""))
            return
        if event.kind == loop.TOOL_RESULT:
            self._finish_call(data)
            return
        if event.kind in (loop.FINAL, loop.ERROR):
            text = data.get("answer") if event.kind == loop.FINAL else data.get("message")
            self._finished = True
            self.pose = replace(self.pose, tray=text or "", tool="", gate_open=True)
            if self.pose.phase != OUTFLOW:
                self._enter(OUTFLOW)

    def _start_call(self, name: str) -> None:
        pin = find_pin(self.pins, name)
        self.pose = replace(self.pose, tool=name, caption="", caption_at=None)
        if pin is None:               # a tool with no pin still names itself in the header
            return
        self._target = pin
        self._enter(SEEK)

    def _finish_call(self, data: dict) -> None:
        pin = self._target
        state = OK if data.get("ok", True) else ERR
        name = data.get("name", "")
        self.pose = replace(
            self.pose,
            glow={**self.pose.glow, name: state},
            caption=shorten(data.get("content", "")),
            caption_at=(pin.x, pin.y) if pin else None,
        )
        self._flash = FLASH_FRAMES
        if self.pose.phase == HOLD:
            self._vy = -PIN_HOP
            self._vx = self.rng.choice((-0.5, 0.5))
            self._enter(FLOW)

    def _decay(self, glow: dict[str, str]) -> dict[str, str]:
        """ACTIVE is a graze and fades; OK/ERR are the last real outcome and stay."""
        return {k: v for k, v in glow.items() if v != ACTIVE}


# ---------- rendering ----------
def cells(pose: Pose, pins: tuple[Pin, ...], width: int = BOARD_W,
          height: int = BOARD_H) -> dict[tuple[int, int], tuple[str, str]]:
    """(x, y) → (char, role). Roles are semantic; colour is chosen when painting,
    so this stays a pure description of the board."""
    out: dict[tuple[int, int], tuple[str, str]] = {}
    _frame(out, width, height)
    _chute(out, pose, width, height)
    _kickers(out, pose, width)
    _pins(out, pose, pins, width)
    _captions(out, pose, width)
    _ball(out, pose)
    return out


def _frame(out: dict, width: int, height: int) -> None:
    for y in range(height):
        out[(0, y)] = (WALL, FRAME)
        out[(width - 1, y)] = (WALL, FRAME)
    for x in range(1, width - 1):
        out[(x, 0)] = (RAIL, FRAME)


def _chute(out: dict, pose: Pose, width: int, height: int) -> None:
    """The exit only exists once there is an answer to let out."""
    centre = width // 2
    for y in range(CHUTE_Y, height):
        out[(centre - CHUTE_HALF, y)] = (CHUTE, CHUTER)
        out[(centre + CHUTE_HALF, y)] = (CHUTE, CHUTER)
    if not pose.gate_open:
        for x in range(centre - CHUTE_HALF + 1, centre + CHUTE_HALF):
            out[(x, GATE_Y)] = (GATE, CHUTER)


def _kickers(out: dict, pose: Pose, width: int) -> None:
    """Side bars, drawn fired on the frame they threw the ball back up."""
    for side, xs in (("left", range(1, 5)), ("right", range(width - 5, width - 1))):
        fired = pose.kicker == side
        for x in xs:
            out[(x, KICKER_Y)] = (KICKER_FIRED if fired else KICKER, FIRE if fired else KICKR)


def _pins(out: dict, pose: Pose, pins: tuple[Pin, ...], width: int) -> None:
    for pin in pins:
        role = pose.glow.get(pin.name, "") if pin.tool else ""
        if (pin.x, pin.y) in pose.ding and not role:
            role = DING
        out[(pin.x, pin.y)] = (TOOL_PIN if pin.tool else DEAD_PIN,
                               role or (TOOL if pin.tool else DEAD))
        if pin.tool:
            _write(out, pin.x - len(pin.name) // 2, pin.y + 1, pin.name,
                   role if role in (OK, ERR, ACTIVE) else LABEL, width)


def _captions(out: dict, pose: Pose, width: int) -> None:
    if pose.cutscene:
        text = f"⟪ {pose.cutscene} ⟫"
        _write(out, max(1, (width - len(text)) // 2), 2, text, TEXT, width)
    if pose.caption and pose.caption_at:
        cx, cy = pose.caption_at
        text = f"⌜{pose.caption}"
        _write(out, min(cx, width - len(text) - 2), max(1, cy - 1), text, CAPTION, width)


def _ball(out: dict, pose: Pose) -> None:
    for i, point in enumerate(pose.trail):
        cell = (round(point[0]), round(point[1]))
        if cell not in out or out[cell][1] in (FRAME, DEAD, CHUTER, KICKR):
            out[cell] = (TRAIL[min(i, len(TRAIL) - 1)], TRAILR)
    if pose.cell:
        out[pose.cell] = (BALL, BALLR)


def _write(out: dict, x: int, y: int, text: str, role: str, width: int) -> None:
    for i, char in enumerate(text):
        px = x + i
        if 0 < px < width - 1:
            out[(px, y)] = (char, role)


def to_text(pose: Pose, pins: tuple[Pin, ...], width: int = BOARD_W,
            height: int = BOARD_H) -> str:
    """Plain board, no colour. What the tests read."""
    grid = cells(pose, pins, width, height)
    return "\n".join(
        "".join(grid.get((x, y), (" ", ""))[0] for x in range(width))
        for y in range(height)
    )
