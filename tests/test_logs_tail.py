"""`GET /logs/tail` must reject `lines` below 1 instead of returning a wrong slice.

`chunks[-0:]` is the whole list and `chunks[-5:]` with a negative `lines`
drops the wrong end, so a non-positive `lines` used to return garbage with 200.
The log directory is pointed at a temp dir so nothing touches the real logs.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from llmw import daemon


@pytest.fixture
def client(monkeypatch, tmp_path):
    (tmp_path / "daemon-1.log").write_text("\n".join(f"line{i}" for i in range(10)))
    monkeypatch.setattr("llmw.config.LOG_DIR", tmp_path)
    app = daemon.build_app()
    app.dependency_overrides[daemon._auth] = lambda: None
    return TestClient(app, raise_server_exceptions=False)


@pytest.mark.parametrize("bad", [0, -1, -5])
def test_non_positive_lines_returns_422(client, bad):
    resp = client.get("/logs/tail", params={"which": "daemon", "lines": bad})
    assert resp.status_code == 422


def test_positive_lines_returns_tail(client):
    resp = client.get("/logs/tail", params={"which": "daemon", "lines": 3})
    assert resp.status_code == 200
    assert resp.json()["lines"] == ["line7", "line8", "line9"]
