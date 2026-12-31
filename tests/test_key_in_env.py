"""Where the server supports it, the key travels in the environment, not on the command line.

vLLM reads VLLM_API_KEY and llama-server reads LLAMA_API_KEY (both checked in
the round-2 report). The Python server of llama.cpp has no such variable and
keeps the flag. A server on the network without a key is still refused.
"""
from __future__ import annotations

import json

import pytest

from tests._stack import KEY, Stack


@pytest.fixture
def stack(monkeypatch, tmp_path):
    s = Stack(monkeypatch, tmp_path)
    yield s
    s.stop()


def _started(stack) -> str:
    assert len(stack.started) == 1
    return json.dumps(stack.started[0])


def test_vllm_gets_the_key_in_its_environment(stack):
    assert stack.serve(stack.vllm_model()).status_code == 200
    assert KEY not in _started(stack)
    got = stack.standin_got()
    assert got["env"] == {"VLLM_API_KEY": KEY}
    assert KEY not in json.dumps(got["argv"])


def test_llama_server_gets_the_key_in_its_environment(stack):
    assert stack.serve(stack.llama_model()).status_code == 200
    assert KEY not in _started(stack)
    got = stack.standin_got()
    assert got["env"] == {"LLAMA_API_KEY": KEY}
    assert KEY not in json.dumps(got["argv"])


def test_python_llama_server_keeps_the_flag(stack):
    repo = stack.llama_model(runtime="python")
    resp = stack.client.post(
        "/serve", headers=stack.headers,
        json={"repo": repo, "wait": False, "overrides": {"host": "127.0.0.1"}})
    assert resp.status_code == 200, resp.text
    cmd = stack.started[0]
    assert cmd[cmd.index("--api_key") + 1] == KEY
    assert stack.standin_got()["env"] == {}
    assert KEY not in resp.text


def test_no_key_on_the_network_is_still_refused(monkeypatch):
    from pathlib import Path

    from llmw import autoconfig
    from llmw.catalog import ModelEntry
    from tests._stack import hardware
    entry = ModelEntry(repo="o/m", size_gb=1.0, runtime="native", binary="/bin/true", context_length=4096)
    with pytest.raises(ValueError, match="api key"):
        autoconfig.plan_llama_cpp(hardware(), entry, Path("/m.gguf"), overrides={"host": "0.0.0.0"})
