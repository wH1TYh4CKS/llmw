"""The daemon compares the bearer token in constant time and refuses everything else with 401."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from llmw import daemon, tokens

KEY = "sk-llmw-made-up-key"
URL = "/client/COMMANDS.md"


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(tokens, "get_api_token", lambda *a, **k: KEY)
    monkeypatch.setattr(daemon, "get_api_token", lambda *a, **k: KEY, raising=False)
    return TestClient(daemon.build_app(), raise_server_exceptions=False)


def test_right_token_passes(client):
    assert client.get(URL, headers={"Authorization": f"Bearer {KEY}"}).status_code == 200


@pytest.mark.parametrize("given", ["wrong", "x", KEY + "x", KEY[:-1], "sk-llmw-mäde-up-key", "ключ"])
def test_other_tokens_get_401(client, given):
    resp = client.get(URL, headers={"Authorization": b"Bearer " + given.encode("utf-8")})
    assert resp.status_code == 401
    assert resp.json() == {"detail": "invalid bearer token"}


def test_wrong_scheme_gets_401(client):
    assert client.get(URL, headers={"Authorization": f"Basic {KEY}"}).status_code == 401


def test_comparison_is_constant_time(client, monkeypatch):
    seen = []
    real = tokens.hmac.compare_digest
    monkeypatch.setattr(tokens.hmac, "compare_digest", lambda a, b: seen.append(1) or real(a, b))
    client.get(URL, headers={"Authorization": "Bearer wrong"})
    assert seen


def test_empty_token_is_refused(client):
    assert client.get(URL, headers={"Authorization": "Bearer "}).status_code == 401
    assert client.get(URL, headers={"Authorization": "Bearer  "}).status_code == 401
