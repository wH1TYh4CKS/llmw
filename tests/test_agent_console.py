"""`console.py` formatters — pure functions, no loop and no terminal."""
from __future__ import annotations

import pytest

from llmw.agent import console, llm, loop
from llmw.agent.console import format_args, format_event, one_line
from llmw.agent.loop import Event


def test_one_line_flattens_and_caps():
    assert one_line("a\n  b\tc") == "a b c"
    assert one_line("x" * 200).endswith("…") and len(one_line("x" * 200)) == 161


def test_format_args_quotes_values():
    assert format_args({"path": "a.py", "n": 3}) == "path='a.py', n='3'"


def test_step_and_tool_lines():
    assert format_event(Event(loop.STEP, {"step": 2, "max_steps": 12})) == "· step 2/12"
    dispatched = format_event(Event(loop.TOOL_DISPATCHED, {"name": "grep", "arguments": {"pattern": "x"}}))
    assert dispatched == "  → grep(pattern='x')"


def test_result_marks_failure():
    ok = format_event(Event(loop.TOOL_RESULT, {"name": "grep", "ok": True, "content": "hit"}))
    err = format_event(Event(loop.TOOL_RESULT, {"name": "grep", "ok": False, "content": "error: x"}))
    assert ok == "  → [ok] hit" and err == "  → [ERR] error: x"


def test_final_is_not_a_transcript_line():
    # The answer is printed by the caller, not repeated in the progress stream.
    assert format_event(Event(loop.FINAL, {"answer": "42", "steps": 1})) is None


class Offline:
    """Stands in for the `llm` module with nothing listening."""

    @staticmethod
    def served_model(base=None, token=None):
        raise llm.DataPlaneDown("no model is being served at http://127.0.0.1:8000 — start one")


def test_preflight_reports_offline_in_one_sentence(monkeypatch, capsys):
    monkeypatch.setattr(console, "llm", Offline)
    assert console.preflight() is None
    err = capsys.readouterr().err
    assert err.startswith("agent offline:") and "llmw use" not in err.splitlines()[0][:14]
    assert "\n" not in err.strip()          # one line, no traceback


def test_oneshot_exits_offline_without_running_a_step(monkeypatch, capsys):
    monkeypatch.setattr(console, "llm", Offline)
    monkeypatch.setattr(console, "run_once", lambda *a, **k: pytest.fail("loop must not start"))
    assert console.run_oneshot("anything") == console.OFFLINE
    assert "step" not in capsys.readouterr().err


def test_repl_exits_offline_before_prompting(monkeypatch):
    monkeypatch.setattr(console, "llm", Offline)
    monkeypatch.setattr("builtins.input", lambda *a: pytest.fail("must not prompt"))
    assert console.run_repl() == console.OFFLINE
