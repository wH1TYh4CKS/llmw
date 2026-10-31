"""`loop.py` against a stub client. No GPU, no socket, no model.

The stub replaces the three functions `predict` uses, so a whole run is a
scripted list of assistant messages. That is the point of the `client` seam:
termination, dispatch order, error recovery and the budget guard are all
testable in milliseconds.
"""
from __future__ import annotations

from llmw.agent import loop
from llmw.agent.loop import Event, LoopConfig, RunResult
from llmw.agent.tools import Registry


def tool_call(name: str, arguments: str = "{}", call_id: str = "c1") -> dict:
    return {"id": call_id, "type": "function",
            "function": {"name": name, "arguments": arguments}}


class StubClient:
    """Plays scripted assistant messages and records every request body."""

    DEFAULT_TIMEOUT = 5.0

    def __init__(self, *messages, fail: Exception | None = None):
        self.script = list(messages)
        self.fail = fail
        self.bodies: list[dict] = []

    def served_model(self, base=None, token=None):
        return "stub-model"

    def build_body(self, messages, model, **kwargs):
        return {"model": model, "messages": list(messages), **kwargs}

    def post_chat(self, body, **kwargs):
        if self.fail:
            raise self.fail
        self.bodies.append(body)
        return {"choices": [{"message": self.script.pop(0)}]}

    def first_message(self, response):
        return response["choices"][0]["message"]


def counting_registry() -> tuple[Registry, list[str]]:
    reg, seen = Registry(), []

    @reg.tool
    def ping(word: str = "x") -> str:
        """Echo a word."""
        seen.append(word)
        return f"pong:{word}"

    return reg, seen


def collect() -> tuple[list[Event], callable]:
    events: list[Event] = []
    return events, events.append


def test_no_tool_call_ends_immediately():
    client = StubClient({"role": "assistant", "content": "42"})
    reg, _ = counting_registry()
    result = loop.run("q", reg, client=client)
    assert isinstance(result, RunResult)
    assert (result.answer, result.steps, result.stopped) == ("42", 1, loop.STOP_FINAL)
    assert result.ok


def test_tool_call_then_answer():
    client = StubClient(
        {"role": "assistant", "content": None, "tool_calls": [tool_call("ping", '{"word": "hi"}')]},
        {"role": "assistant", "content": "done"},
    )
    reg, seen = counting_registry()
    result = loop.run("q", reg, client=client)
    assert seen == ["hi"]
    assert (result.answer, result.steps) == ("done", 2)


def test_tool_result_is_fed_back_into_the_next_request():
    client = StubClient(
        {"role": "assistant", "content": None, "tool_calls": [tool_call("ping")]},
        {"role": "assistant", "content": "ok"},
    )
    reg, _ = counting_registry()
    loop.run("q", reg, client=client)
    second = client.bodies[1]["messages"]
    assert second[-1] == {"role": "tool", "tool_call_id": "c1", "content": "pong:x"}
    # The assistant turn that *requested* the tool must be replayed verbatim,
    # or the tool message has nothing to attach to.
    assert second[-2]["tool_calls"][0]["function"]["name"] == "ping"


def test_schemas_are_attached_to_every_request():
    client = StubClient({"role": "assistant", "content": "hi"})
    reg, _ = counting_registry()
    loop.run("q", reg, client=client)
    assert client.bodies[0]["tools"][0]["function"]["name"] == "ping"


def test_failing_tool_does_not_end_the_run():
    reg = Registry()

    @reg.tool
    def boom() -> str:
        """Always fails."""
        raise RuntimeError("kaboom")

    client = StubClient(
        {"role": "assistant", "content": None, "tool_calls": [tool_call("boom")]},
        {"role": "assistant", "content": "recovered"},
    )
    result = loop.run("q", reg, client=client)
    assert result.answer == "recovered"
    assert "kaboom" in client.bodies[1]["messages"][-1]["content"]


def test_unknown_tool_is_recoverable():
    client = StubClient(
        {"role": "assistant", "content": None, "tool_calls": [tool_call("nope")]},
        {"role": "assistant", "content": "fine"},
    )
    reg, _ = counting_registry()
    result = loop.run("q", reg, client=client)
    assert result.ok and "no tool named" in client.bodies[1]["messages"][-1]["content"]


def test_budget_stops_a_model_that_never_answers():
    calls = [{"role": "assistant", "content": None, "tool_calls": [tool_call("ping")]}] * 10
    client = StubClient(*calls)
    reg, seen = counting_registry()
    result = loop.run("q", reg, cfg=LoopConfig(max_steps=3), client=client)
    assert result.stopped == loop.STOP_MAX_STEPS
    assert result.steps == 3 and len(seen) == 3
    assert "3 steps" in result.answer


def test_transport_failure_is_returned_not_raised():
    client = StubClient(fail=ConnectionError("data plane down"))
    reg, _ = counting_registry()
    result = loop.run("q", reg, client=client)
    assert result.stopped == loop.STOP_ERROR
    assert "ConnectionError" in result.answer


def test_events_describe_the_whole_run():
    client = StubClient(
        {"role": "assistant", "content": None, "tool_calls": [tool_call("ping")]},
        {"role": "assistant", "content": "done"},
    )
    reg, _ = counting_registry()
    events, publish = collect()
    loop.run("q", reg, publish=publish, client=client)
    kinds = [e.kind for e in events]
    assert kinds == [
        loop.CYCLE_BEGIN, loop.STEP, loop.TOOL_DISPATCHED, loop.TOOL_RESULT,
        loop.STEP, loop.FINAL,
    ]
    assert events[2].data["name"] == "ping"
    assert events[3].data["ok"] is True
    assert events[-1].data["answer"] == "done"


def test_a_broken_subscriber_cannot_break_the_run():
    def publish(_event):
        raise RuntimeError("widget is gone")

    client = StubClient({"role": "assistant", "content": "still fine"})
    reg, _ = counting_registry()
    assert loop.run("q", reg, publish=publish, client=client).answer == "still fine"


def test_history_carries_the_previous_turn():
    client = StubClient({"role": "assistant", "content": "second"})
    reg, _ = counting_registry()
    history = [{"role": "system", "content": "s"}, {"role": "user", "content": "first"},
               {"role": "assistant", "content": "one"}]
    loop.run("second question", reg, history=history, client=client)
    sent = client.bodies[0]["messages"]
    assert [m["content"] for m in sent] == ["s", "first", "one", "second question"]


class DownClient(StubClient):
    """The data plane vanished between two steps."""

    def post_chat(self, body, **kwargs):
        raise loop.llm.DataPlaneDown("no model is being served at http://127.0.0.1:8000 — start one")


def test_offline_answer_is_a_sentence_not_a_traceback():
    reg, _ = counting_registry()
    result = loop.run("q", reg, client=DownClient())
    assert result.stopped == loop.STOP_ERROR
    assert result.answer.startswith("no model is being served")
    assert "Error" not in result.answer and "HTTPConnectionPool" not in result.answer
