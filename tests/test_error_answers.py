"""Bad input and a missing Hub repo end in one line and a 4xx, never in a 500 or a traceback."""
from __future__ import annotations

import json

import httpx
import pytest
from huggingface_hub.errors import (
    GatedRepoError,
    HfHubHTTPError,
    RepositoryNotFoundError,
)

from llmw import catalog, cli, downloader
from llmw.catalog import ModelEntry
from tests._stack import Stack


@pytest.fixture
def stack(monkeypatch, tmp_path):
    s = Stack(monkeypatch, tmp_path)
    yield s
    s.stop()


def _hub_fails(monkeypatch, kind, status):
    def fail(repo, revision="main"):
        response = httpx.Response(status, request=httpx.Request("GET", "http://hub.invalid/x"))
        raise kind("first line\n\nsecond line", response=response)

    monkeypatch.setattr(downloader, "fetch_repo_metadata", fail)


def _one_line(text: str) -> bool:
    return bool(text.strip()) and len(text.strip().splitlines()) == 1 and "Traceback" not in text


HUB_CASES = [(RepositoryNotFoundError, 401, 404), (HfHubHTTPError, 404, 404),
             (GatedRepoError, 403, 403), (HfHubHTTPError, 500, 502)]


@pytest.mark.parametrize("kind,hub_status,answer", HUB_CASES)
@pytest.mark.parametrize("path", ["/catalog/pull", "/serve"])
def test_daemon_answers_a_hub_error_with_one_line(stack, monkeypatch, path, kind, hub_status, answer):
    _hub_fails(monkeypatch, kind, hub_status)
    resp = stack.client.post(path, json={"repo": "org/no-such"}, headers=stack.headers)
    assert resp.status_code == answer, resp.text
    detail = resp.json()["detail"]
    assert _one_line(detail) and "org/no-such" in detail


def test_serve_with_an_unknown_runtime_is_422(stack):
    repo = stack.llama_model()
    resp = stack.client.post("/serve", json={"repo": repo, "wait": False,
                             "overrides": {"host": "127.0.0.1", "runtime": "bogus"}}, headers=stack.headers)
    assert resp.status_code == 422, resp.text
    assert "bogus" in resp.json()["detail"]


def test_plan_and_serve_with_an_unknown_quant_are_422(stack):
    repo = stack.llama_model()
    overrides = {"host": "127.0.0.1", "quant": "nope"}
    plan = stack.get("/plan", repo=repo, overrides=json.dumps(overrides))
    serve = stack.client.post("/serve", json={"repo": repo, "wait": False, "overrides": overrides},
                              headers=stack.headers)
    for resp in (plan, serve):
        assert resp.status_code == 422, resp.text
        assert "nope" in resp.json()["detail"]


@pytest.mark.parametrize("command", [["pull"], ["use"]])
def test_without_a_daemon_a_missing_repo_is_one_line(stack, monkeypatch, capsys, command):
    _hub_fails(monkeypatch, RepositoryNotFoundError, 401)
    assert cli.main([*command, "org/no-such"]) == 1
    err = capsys.readouterr().err
    assert _one_line(err) and "org/no-such" in err


@pytest.mark.parametrize("command", [["pull"], ["use"]])
def test_without_a_daemon_a_local_name_that_cannot_be_pulled_is_one_line(stack, capsys, command):
    catalog.upsert(ModelEntry(repo="local:snapshot", local_path=str(stack.root / "gone")))
    assert cli.main([*command, "local:snapshot"]) == 2
    err = capsys.readouterr().err
    assert _one_line(err) and "not a model name" in err
