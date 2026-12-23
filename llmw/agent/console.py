"""Stage 4 — the boring subscriber.

`llmw agent "..."` is the loop plus one function that turns events into lines.
It exists to prove the point the pinball screen later makes with a ball: the
loop does not know it is being watched, and two very different renderers can
watch the same run.
"""
from __future__ import annotations

import sys
from typing import Any

from llmw.agent import llm, loop
from llmw.agent.builtins import default_registry
from llmw.agent.llm import DataPlaneDown
from llmw.agent.loop import Event, LoopConfig, RunResult

OFFLINE = 2

ARROW = "→"
PREVIEW_CHARS = 160


def one_line(text: str, limit: int = PREVIEW_CHARS) -> str:
    """Transcript lines must stay one line: a tool result is often a whole file
    and the shape of the run is what the reader is here for."""
    flat = " ".join((text or "").split())
    return flat if len(flat) <= limit else flat[:limit] + "…"


def format_args(arguments: dict[str, Any]) -> str:
    return ", ".join(f"{k}={one_line(str(v), 60)!r}" for k, v in arguments.items())


def format_event(event: Event) -> str | None:
    """Event → transcript line, or None for events the CLI does not show."""
    data = event.data
    if event.kind == loop.CYCLE_BEGIN:
        return f"· tools: {', '.join(data.get('tools', ()))}"
    if event.kind == loop.STEP:
        return f"· step {data['step']}/{data['max_steps']}"
    if event.kind == loop.TOOL_DISPATCHED:
        return f"  {ARROW} {data['name']}({format_args(data.get('arguments', {}))})"
    if event.kind == loop.TOOL_RESULT:
        mark = "ok" if data.get("ok") else "ERR"
        return f"  {ARROW} [{mark}] {one_line(data.get('content', ''))}"
    if event.kind == loop.ERROR:
        return f"! {data.get('message', '')}"
    return None


def printer(stream=sys.stderr):
    """Subscriber factory. Progress goes to stderr so `llmw agent ... > out.txt`
    keeps only the answer."""

    def publish(event: Event) -> None:
        line = format_event(event)
        if line:
            print(line, file=stream, flush=True)

    return publish


def preflight(cfg: LoopConfig | None = None) -> str | None:
    """Name of the served model, or None if the data plane is down.

    Checked before the first step so an offline agent says one sentence instead
    of printing a step counter and then a transport traceback.
    """
    cfg = cfg or LoopConfig()
    try:
        return cfg.model or llm.served_model(cfg.base, cfg.token)
    except DataPlaneDown as exc:
        print(f"agent offline: {exc}", file=sys.stderr)
        return None


def run_once(task: str, *, root: str | None = None, cfg: LoopConfig | None = None,
             quiet: bool = False, allow_bash: bool = False) -> RunResult:
    registry, _workspace = default_registry(root, allow_bash=allow_bash)
    return loop.run(task, registry, publish=None if quiet else printer(), cfg=cfg)


def run_oneshot(task: str, **kwargs: Any) -> int:
    cfg = kwargs.get("cfg")
    if preflight(cfg) is None:
        return OFFLINE
    result = run_once(task, **kwargs)
    print(result.answer)
    return 0 if result.ok else 1


def run_repl(*, root: str | None = None, cfg: LoopConfig | None = None,
             allow_bash: bool = False) -> int:
    """Multi-turn: the message list carries across prompts, so the second turn
    can say "and the other one" and mean it. /reset drops it."""
    registry, workspace = default_registry(root, allow_bash=allow_bash)
    cfg = cfg or LoopConfig()
    model = preflight(cfg)
    if model is None:
        return OFFLINE
    history: list[dict[str, Any]] | None = None
    print(f"llmw agent — {model} — workspace {workspace.root}\n"
          f"tools: {', '.join(registry.names())}\n/reset clears memory, /exit quits")
    while True:
        try:
            task = input("\nagent> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not task:
            continue
        if task in ("/exit", "/quit"):
            return 0
        if task == "/reset":
            history = None
            print("· memory cleared")
            continue
        result = loop.run(task, registry, publish=printer(), cfg=cfg, history=history)
        history = list(result.messages)
        print(f"\n{result.answer}")
