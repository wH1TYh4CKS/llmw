"""`GET /plan` must answer a malformed `overrides` query with 400, not 500.

`overrides` arrives as a JSON string in the query. A client typo is a client
error; the daemon used to let `json.loads` raise and surfaced it as a 500.
Catalog and hardware lookups are stubbed so nothing touches disk or network.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from llmw import daemon


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(daemon.catalog, "refresh_entry", lambda repo: object())
    monkeypatch.setattr(daemon.catalog, "get", lambda repo: object())
    monkeypatch.setattr(daemon.hardware, "detect", lambda: object())
    app = daemon.build_app()
    app.dependency_overrides[daemon._auth] = lambda: None
    return TestClient(app, raise_server_exceptions=False)


@pytest.mark.parametrize("bad", ["{not json", "[1, 2]", '"text"', "5"])
def test_bad_overrides_returns_400(client, bad):
    resp = client.get("/plan", params={"repo": "org/model", "overrides": bad})
    assert resp.status_code == 400
    assert "overrides" in resp.json()["detail"]
