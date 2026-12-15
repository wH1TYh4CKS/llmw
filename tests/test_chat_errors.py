"""An HTTPError that carries no response must not crash the chat error handlers.

`requests.HTTPError` can be raised without a response object (for example by a
wrapper or an adapter). `run_oneshot` and `run_repl` read `exc.response.status_code`,
which raised AttributeError instead of printing the error and returning 1.
"""
from __future__ import annotations

import requests

from llmw import chat


def _patch(monkeypatch):
    monkeypatch.setattr(chat, "AdminClient", lambda: type("C", (), {"is_up": lambda self: False})())
    monkeypatch.setattr(chat, "_active_repo", lambda client: "org/model")
    monkeypatch.setattr(chat, "get_api_token", lambda: "t")

    def boom(*a, **k):
        raise requests.HTTPError("no response attached")

    monkeypatch.setattr(chat, "_stream_chat", boom)


def test_oneshot_http_error_without_response(monkeypatch, capsys):
    _patch(monkeypatch)
    assert chat.run_oneshot("hi") == 1
    assert "vLLM error" in capsys.readouterr().err


def test_repl_http_error_without_response(monkeypatch, capsys):
    _patch(monkeypatch)
    answers = iter(["hello", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    assert chat.run_repl() == 0
    assert "vLLM error" in capsys.readouterr().err
