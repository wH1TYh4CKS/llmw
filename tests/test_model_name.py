"""A model name decides a folder under the model store; an odd one must not leave it."""
from __future__ import annotations

import pytest

from llmw import catalog
from llmw.catalog import ModelEntry
from tests._stack import Stack

BAD = ["../x", "a/../b", "..", ".", "a/b/c", "/etc/passwd", "a:b", "org/mo:del", "", "a\\b",
       "org/ model", ".hidden/model", "org/.model", "x" * 97, "org/" + "x" * 97, "a\x00b", "mödel/x"]
GOOD = ["org/model", "Qwen/Qwen3.6-27B-FP8", "YTan2000/R2-DeepSeek-V4-Flash-0731-TQ3_4S", "R2_TQ3_4S", "_a/b_c"]


@pytest.fixture
def stack(monkeypatch, tmp_path):
    s = Stack(monkeypatch, tmp_path)
    yield s
    s.stop()


@pytest.mark.parametrize("name", BAD)
def test_odd_names_are_refused(stack, name):
    with pytest.raises(ValueError, match="not a model name"):
        catalog.local_path_for(name)


@pytest.mark.parametrize("name", GOOD)
def test_real_names_keep_working(stack, name):
    path = catalog.local_path_for(name)
    assert path.parent == stack.models
    assert path.name == name.replace("/", "__")


def test_the_error_text_is_short(stack):
    with pytest.raises(ValueError) as err:
        catalog.local_path_for("x" * 5000)
    assert len(str(err.value)) < 120


def test_an_odd_name_is_not_downloaded_and_does_not_break_the_list(stack):
    catalog.upsert(ModelEntry(repo="local:snapshot", local_path=str(stack.root)))
    stack.vllm_model("org/good")
    assert catalog.is_downloaded("../x") is False
    resp = stack.get("/catalog")
    assert resp.status_code == 200, resp.text
    shown = {m["repo"]: m["downloaded"] for m in resp.json()["models"]}
    assert shown == {"local:snapshot": False, "org/good": True}


@pytest.mark.parametrize("method,path,kw", [
    ("post", "/serve", {"json": {"repo": "../../etc", "wait": False}}),
    ("post", "/catalog/pull", {"json": {"repo": "a:b"}}),
    ("get", "/progress", {"params": {"repo": "a/b/c"}}),
])
def test_daemon_answers_422_not_500(stack, method, path, kw):
    resp = getattr(stack.client, method)(path, headers=stack.headers, **kw)
    assert resp.status_code == 422, resp.text
    assert "not a model name" in resp.text
