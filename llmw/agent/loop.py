"""Stage 2 — the loop IS the agent.

There is no intelligence in this file. It is:

    predict → got tool calls? → execute → append results → predict again
                             → no tool calls? → that reply is the answer

Everything people mean by "agent" is that `while`. The model contributes one
step at a time and remembers nothing; the growing `messages` list is the memory,
and this loop is what keeps handing it back.

Two things stop it: the model declining to call a tool (a real answer) or
`max_steps` (the guard against a model that has fallen in love with a tool).
Tool failures are not a third: they are appended as text and the model gets
another go, because "your path was wrong" is information it can act on.

Progress is published as events rather than printed. The CLI subscribes and
prints them; the pinball screen subscribes and animates them. Neither is the
loop's business.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from llmw.agent import llm
from llmw.agent.tools import Registry, ToolCall, ToolResult, parse_calls

DEFAULT_SYSTEM = (
    "You are a terse engineering assistant running on a local machine. "
    "You have tools; use them to check facts instead of guessing, one step at a time. "
    "When you have the answer, reply in plain prose with no further tool calls."
)

CYCLE_BEGIN = "cycle_begin"
TOOL_DISPATCHED = "tool_dispatched"
TOOL_RESULT = "tool_result"
STEP = "step"
FINAL = "final"
ERROR = "error"

STOP_FINAL = "final"
STOP_MAX_STEPS = "max_steps"
STOP_ERROR = "error"


@dataclass(frozen=True)
class Event:
    """One thing that happened, as data. Subscribers decide what it looks like."""

    kind: str
    data: dict[str, Any] = field(default_factory=dict)


Publish = Callable[[Event], None]


@dataclass(frozen=True)
class LoopConfig:
    """Knobs, gathered so they thread through as one argument."""

    system: str = DEFAULT_SYSTEM
    max_steps: int = 12
    max_tokens: int = 1024
    temperature: float = 0.0
    think: bool = False
    model: str | None = None
    base: str | None = None
    token: str | None = None
    timeout: float = llm.DEFAULT_TIMEOUT


@dataclass(frozen=True)
class RunResult:
    """The whole run, after the fact."""

    answer: str
    steps: int
    stopped: str
    messages: tuple[dict[str, Any], ...]

    @property
    def ok(self) -> bool:
        return self.stopped == STOP_FINAL


def emit(publish: Publish | None, kind: str, **data: Any) -> None:
    """Publishing must never be able to break a run — a subscriber with a full
    queue or a dead widget is its own problem."""
    if publish is None:
        return
    try:
        publish(Event(kind, data))
    except Exception:  # noqa: BLE001
        pass


def opening_messages(task: str, system: str) -> list[dict[str, Any]]:
    return [{"role": "system", "content": system}, {"role": "user", "content": task}]


def predict(messages: list[dict[str, Any]], registry: Registry, cfg: LoopConfig,
            client: Any = llm) -> dict[str, Any]:
    """One turn of the vending machine, with schemas attached.

    `client` is the seam: tests pass a stub with the same two functions and the
    whole loop runs with no GPU in the room.
    """
    model = cfg.model or client.served_model(cfg.base, cfg.token)
    body = client.build_body(
        messages, model,
        max_tokens=cfg.max_tokens, temperature=cfg.temperature,
        think=cfg.think, tools=registry.schemas(),
    )
    response = client.post_chat(body, base=cfg.base, token=cfg.token, timeout=cfg.timeout)
    return client.first_message(response)


def assistant_turn(message: dict[str, Any]) -> dict[str, Any]:
    """The assistant message, trimmed to what the server will accept back.

    vLLM rejects a replayed message carrying `reasoning`/`annotations`, and the
    `tool_calls` entries must survive verbatim or the tool results that follow
    have nothing to attach to.
    """
    turn: dict[str, Any] = {"role": "assistant", "content": message.get("content") or ""}
    if message.get("tool_calls"):
        turn["tool_calls"] = message["tool_calls"]
    return turn


def execute(calls: tuple[ToolCall, ...], registry: Registry,
            publish: Publish | None = None) -> list[ToolResult]:
    """Run each requested tool in order, announcing both halves of each call."""
    results: list[ToolResult] = []
    for call in calls:
        emit(publish, TOOL_DISPATCHED, name=call.name, arguments=call.arguments, call_id=call.id)
        result = registry.dispatch(call)
        emit(publish, TOOL_RESULT, name=result.name, ok=result.ok,
             content=result.content, call_id=result.call_id)
        results.append(result)
    return results


def run(task: str, registry: Registry, *, publish: Publish | None = None,
        cfg: LoopConfig | None = None, history: list[dict[str, Any]] | None = None,
        client: Any = llm) -> RunResult:
    """Drive the loop until the model answers, the budget runs out, or the
    request itself fails."""
    cfg = cfg or LoopConfig()
    messages = list(history) if history else opening_messages(task, cfg.system)
    if history is not None:
        messages.append({"role": "user", "content": task})
    emit(publish, CYCLE_BEGIN, task=task, tools=registry.names(), max_steps=cfg.max_steps)

    for step in range(1, cfg.max_steps + 1):
        emit(publish, STEP, step=step, max_steps=cfg.max_steps)
        try:
            message = predict(messages, registry, cfg, client=client)
        except Exception as exc:  # noqa: BLE001 — the data plane is allowed to be down
            # A DataPlaneDown already reads as a sentence; anything else needs
            # its type to be identifiable at all.
            detail = str(exc) if isinstance(exc, llm.DataPlaneDown) else f"{type(exc).__name__}: {exc}"
            emit(publish, ERROR, message=detail, step=step)
            return RunResult(detail, step, STOP_ERROR, tuple(messages))

        messages.append(assistant_turn(message))
        calls = parse_calls(message)
        if not calls:
            answer = message.get("content") or ""
            emit(publish, FINAL, answer=answer, steps=step)
            return RunResult(answer, step, STOP_FINAL, tuple(messages))

        for result in execute(calls, registry, publish):
            messages.append(result.message())

    exhausted = f"stopped after {cfg.max_steps} steps without a final answer"
    emit(publish, ERROR, message=exhausted, step=cfg.max_steps)
    return RunResult(exhausted, cfg.max_steps, STOP_MAX_STEPS, tuple(messages))
