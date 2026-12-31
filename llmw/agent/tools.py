"""Stage 1 — teaching the model to ask.

A tool is two things bolted together: a JSON schema the model reads, and a
Python function only we can call. The model never runs anything; it emits a
`tool_calls` entry naming a tool and its arguments, and this module is what
turns that name back into a call.

    reg = Registry()

    @reg.tool
    def add(a: int, b: int) -> str:
        "Add two integers."
        return str(a + b)

    reg.schemas()          # -> what goes in the request
    reg.dispatch(call)     # -> ToolResult, never raises
"""
from __future__ import annotations

import inspect
import json
import typing
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from llmw.tokens import mask_text

NAME_TYPES: dict[str, str] = {
    "str": "string", "int": "integer", "float": "number",
    "bool": "boolean", "list": "array", "dict": "object",
}

JSON_TYPES: dict[Any, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}


def json_type(annotation: Any) -> str:
    """Python annotation → JSON-schema type.

    Annotations arrive as *strings* from any module using
    `from __future__ import annotations` — which is every module in this repo —
    so the name is matched too. Getting this wrong is silent: the tool still
    registers, the model just gets told every argument is a string and dutifully
    sends `"3"` where the function wanted `3`.

    Unknown annotations become strings: a wrong-but-present type still lets the
    model call the tool, while a missing one makes some servers reject the
    entire request.
    """
    if isinstance(annotation, str):
        return NAME_TYPES.get(annotation.strip(), "string")
    return JSON_TYPES.get(annotation, "string")


def describe(fn: Callable[..., Any]) -> str:
    """The docstring IS the prompt — it is the only thing the model reads to
    decide whether this tool fits. Kept as one line on purpose."""
    doc = inspect.getdoc(fn) or ""
    return doc.strip().split("\n\n")[0].replace("\n", " ") or fn.__name__


def parameters_schema(fn: Callable[..., Any]) -> dict[str, Any]:
    """Signature → JSON schema. Params without a default are required."""
    properties: dict[str, Any] = {}
    required: list[str] = []
    try:
        hints = typing.get_type_hints(fn)
    except Exception:  # noqa: BLE001 — an unresolvable hint must not kill registration
        hints = {}
    for name, param in inspect.signature(fn).parameters.items():
        if name.startswith("_"):
            continue
        properties[name] = {"type": json_type(hints.get(name, param.annotation))}
        if param.default is inspect.Parameter.empty:
            required.append(name)
    return {"type": "object", "properties": properties, "required": required}


@dataclass(frozen=True)
class Tool:
    """Schema plus implementation. Frozen: a registry entry never mutates."""

    name: str
    description: str
    parameters: dict[str, Any]
    fn: Callable[..., str]

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass(frozen=True)
class ToolCall:
    """One request to act, already parsed out of the wire format."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ToolResult:
    """What goes back to the model. `ok=False` results are still *sent* — an
    error the model can read is a chance to correct itself; a raised exception
    is a dead loop."""

    call_id: str
    name: str
    content: str
    ok: bool = True

    def message(self) -> dict[str, Any]:
        return {"role": "tool", "tool_call_id": self.call_id, "content": self.content}


def parse_calls(message: dict[str, Any]) -> tuple[ToolCall, ...]:
    """Wire `tool_calls` → our dataclass. Arguments arrive as a JSON *string*;
    a model that emits malformed JSON is normal, so that is a ToolCall with the
    raw text preserved rather than an exception here."""
    calls: list[ToolCall] = []
    for raw in message.get("tool_calls") or []:
        fn = raw.get("function") or {}
        text = fn.get("arguments") or "{}"
        try:
            args = json.loads(text) if isinstance(text, str) else dict(text)
        except json.JSONDecodeError:
            args = {"__malformed__": text}
        calls.append(ToolCall(id=raw.get("id") or "", name=fn.get("name") or "", arguments=args))
    return tuple(calls)


class Registry:
    """The set of things the model is allowed to want."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def add(self, tool: Tool) -> Tool:
        self._tools[tool.name] = tool
        return tool

    def tool(self, fn: Callable[..., str]) -> Callable[..., str]:
        """Decorator. Name, description and schema all come from the function
        itself, so a tool cannot drift from the schema advertising it."""
        self.add(Tool(
            name=fn.__name__,
            description=describe(fn),
            parameters=parameters_schema(fn),
            fn=fn,
        ))
        return fn

    def names(self) -> tuple[str, ...]:
        return tuple(self._tools)

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def schemas(self) -> list[dict[str, Any]]:
        return [t.schema() for t in self._tools.values()]

    def dispatch(self, call: ToolCall) -> ToolResult:
        """Name → call. Every failure becomes a readable result, never a raise:
        unknown tool, malformed arguments, wrong argument names, and the tool's
        own exceptions all come back as text the model gets to see."""
        tool = self.get(call.name)
        if tool is None:
            return ToolResult(call.id, call.name, ok=False, content=(
                f"error: no tool named {call.name!r}. available: {', '.join(self.names())}"
            ))
        if "__malformed__" in call.arguments:
            return ToolResult(call.id, call.name, ok=False, content=(
                "error: arguments were not valid JSON. Send a JSON object matching the schema."
            ))
        try:
            return ToolResult(call.id, call.name, content=mask_text(str(tool.fn(**call.arguments))))
        except TypeError as exc:
            return ToolResult(call.id, call.name, ok=False,
                              content=mask_text(f"error: bad arguments for {call.name}: {exc}"))
        except Exception as exc:  # noqa: BLE001 — a tool crash is data, not a loop end
            return ToolResult(call.id, call.name, ok=False,
                              content=mask_text(f"error: {type(exc).__name__}: {exc}"))
