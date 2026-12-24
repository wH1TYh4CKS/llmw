"""A damaged index file so deep that the JSON reader gives up still counts as not downloaded."""
from __future__ import annotations

import pytest

from tests._stack import Stack


@pytest.fixture
def stack(monkeypatch, tmp_path):
    s = Stack(monkeypatch, tmp_path)
    yield s
    s.stop()
def test_a_very_deep_index_file_is_not_downloaded_and_the_list_works(stack):
    stack.vllm_model("org/deep")
    (stack.models / "org__deep" / "model.safetensors.index.json").write_text("[" * 100_000)
    stack.vllm_model("org/good")
    resp = stack.get("/catalog")
    assert resp.status_code == 200, resp.text
    shown = {m["repo"]: m["downloaded"] for m in resp.json()["models"]}
    assert shown == {"org/deep": False, "org/good": True}

