"""`tools.py` — schema derivation and dispatch. No network, no model.

Dispatch is where a badly behaved model meets the process, so every failure
mode it can produce has a test: a tool that does not exist, arguments that are
not JSON, arguments of the wrong shape, and a tool that raises.
"""
from __future__ import annotations

from llmw.agent.tools import Registry, ToolCall, parse_calls


def build_registry() -> Registry:
    reg = Registry()

    @reg.tool
    def add(a: int, b: int = 1) -> str:
        """Add two integers.

        Second paragraph is not part of the description.
        """
        return str(a + b)

    @reg.tool
    def boom() -> str:
        """Always fails."""
        raise RuntimeError("kaboom")

    return reg


def test_schema_comes_from_the_signature():
    fn = build_registry().schemas()[0]["function"]
    assert fn["name"] == "add"
    assert fn["description"] == "Add two integers."
    assert fn["parameters"]["properties"] == {"a": {"type": "integer"}, "b": {"type": "integer"}}
    # `b` has a default, so it is optional — the model may omit it.
    assert fn["parameters"]["required"] == ["a"]


def test_parse_calls_reads_json_string_arguments():
    message = {"tool_calls": [
        {"id": "c1", "function": {"name": "add", "arguments": '{"a": 2, "b": 3}'}}
    ]}
    (call,) = parse_calls(message)
    assert (call.id, call.name, call.arguments) == ("c1", "add", {"a": 2, "b": 3})


def test_parse_calls_survives_malformed_json():
    message = {"tool_calls": [{"id": "c1", "function": {"name": "add", "arguments": "{a: 2"}}]}
    (call,) = parse_calls(message)
    assert call.arguments["__malformed__"] == "{a: 2"


def test_no_tool_calls_is_empty_not_none():
    assert parse_calls({"content": "hello"}) == ()


def test_dispatch_runs_the_function():
    result = build_registry().dispatch(ToolCall("c1", "add", {"a": 2, "b": 3}))
    assert (result.ok, result.content) == (True, "5")
    assert result.message() == {"role": "tool", "tool_call_id": "c1", "content": "5"}


def test_unknown_tool_is_a_readable_result_not_a_raise():
    result = build_registry().dispatch(ToolCall("c1", "teleport", {}))
    assert result.ok is False
    assert "no tool named 'teleport'" in result.content
    assert "add" in result.content  # the model is told what it *could* call


def test_malformed_arguments_are_a_readable_result():
    result = build_registry().dispatch(ToolCall("c1", "add", {"__malformed__": "{a:"}))
    assert result.ok is False and "not valid JSON" in result.content


def test_wrong_argument_names_are_a_readable_result():
    result = build_registry().dispatch(ToolCall("c1", "add", {"x": 1}))
    assert result.ok is False and "bad arguments" in result.content


def test_tool_exception_becomes_content():
    result = build_registry().dispatch(ToolCall("c1", "boom", {}))
    assert result.ok is False and "RuntimeError: kaboom" in result.content
