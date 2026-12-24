"""A llama.cpp server on the network without a key is refused with a 422 that says why."""
from __future__ import annotations

import json

import pytest

from tests._stack import Stack


@pytest.fixture
def stack(monkeypatch, tmp_path):
    s = Stack(monkeypatch, tmp_path)
    yield s
    s.stop()
def test_plan_of_a_keyless_network_llama_cpp_server_is_422(stack):
    repo = stack.llama_model()
    resp = stack.get("/plan", repo=repo, overrides=json.dumps({"host": "0.0.0.0", "api_key": ""}))
    assert resp.status_code == 422, resp.text
    assert "api key" in resp.text.lower()


def test_serve_of_a_keyless_network_llama_cpp_server_is_422(stack):
    repo = stack.llama_model()
    resp = stack.client.post(
        "/serve", headers=stack.headers,
        json={"repo": repo, "wait": False, "overrides": {"host": "0.0.0.0", "api_key": ""}})
    assert resp.status_code == 422, resp.text
    assert "api key" in resp.text.lower()
    assert stack.started == []

