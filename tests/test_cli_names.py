"""Command line: odd model names stop early, and a daemon error is one line of text."""
from __future__ import annotations

import json

import pytest
import requests

from llmw import catalog, cli
from tests._stack import Stack


@pytest.fixture
def stack(monkeypatch, tmp_path):
    s = Stack(monkeypatch, tmp_path)
    yield s
    s.stop()
ODD = ["../x", "a/b/c", "a:b", "x" * 200]
CALLS = [["pull"], ["plan"], ["use"], ["remove"]]


@pytest.mark.parametrize("name", ODD)
@pytest.mark.parametrize("cmd", CALLS)
def test_odd_name_on_the_command_line(stack, monkeypatch, capsys, cmd, name):
    def no_network():
        raise AssertionError("the network was asked")

    monkeypatch.setattr(cli, "_client", no_network)
    assert cli.main([*cmd, name]) == 2
    err = capsys.readouterr().err
    assert err.startswith("not a model name: ") and err.count("\n") == 1 and len(err) < 130


@pytest.mark.parametrize("cmd", [["plan"], ["remove"]])
def test_a_catalog_name_with_a_colon_keeps_working(stack, capsys, cmd):
    catalog.upsert(catalog.ModelEntry(repo="local:snapshot", local_path=str(stack.root)))
    assert cli.main([*cmd, "local:snapshot"]) in (0, 1)
    assert "not a model name" not in capsys.readouterr().err


class _Boom:
    def __init__(self, status, detail):
        resp = requests.Response()
        resp.status_code = status
        resp._content = json.dumps({"detail": detail}).encode()
        self.err = requests.HTTPError(f"{status} Client Error", response=resp)

    def __getattr__(self, name):
        def call(*a, **k):
            raise self.err
        return call


@pytest.mark.parametrize("status,detail", [(404, "unknown repo org/x; pull it first"), (409, "busy\nnow"), (422, "no key")])
@pytest.mark.parametrize("cmd", [["pull", "org/x"], ["plan", "org/x"], ["use", "org/x"], ["remove", "org/x"]])
def test_daemon_http_error_is_one_line(stack, monkeypatch, capsys, cmd, status, detail):
    monkeypatch.setattr(cli, "_client", lambda: _Boom(status, detail))
    assert cli.main(cmd) == 1
    captured = capsys.readouterr()
    assert captured.err.count("\n") == 1 and "Traceback" not in captured.err
    assert detail.replace("\n", " ") in captured.err
