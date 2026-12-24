"""One damaged model.safetensors.index.json must not break the model list."""
from __future__ import annotations

import json

import pytest

from llmw import catalog
from tests._stack import Stack


@pytest.fixture
def stack(monkeypatch, tmp_path):
    s = Stack(monkeypatch, tmp_path)
    yield s
    s.stop()


def _model_with_index(stack, repo, index_bytes, shards=("a.safetensors",)):
    stack.vllm_model(repo)
    folder = stack.models / repo.replace("/", "__")
    for name in shards:
        (folder / name).write_bytes(b"x")
    (folder / "model.safetensors.index.json").write_bytes(index_bytes)


def _idx(weight_map):
    return json.dumps({"weight_map": weight_map}).encode()


DAMAGED = [
    b"{not json",
    b"\xff\xfe\x00",
    b"[]",
    b"null",
    b'"text"',
    b"{}",
    json.dumps({"weight_map": None}).encode(),
    json.dumps({"weight_map": ["a.safetensors"]}).encode(),
    json.dumps({"weight_map": {}}).encode(),
    json.dumps({"weight_map": {"w": 5}}).encode(),
    json.dumps({"weight_map": {"w": ["a.safetensors"]}}).encode(),
    json.dumps({"weight_map": {"w": "../a.safetensors"}}).encode(),
    json.dumps({"weight_map": {"w": "/etc/hostname"}}).encode(),
    json.dumps({"weight_map": {"w": "missing.safetensors"}}).encode(),
]


@pytest.mark.parametrize("raw", DAMAGED)
def test_damaged_index_means_not_downloaded(stack, raw):
    _model_with_index(stack, "org/bad", raw)
    assert catalog.is_downloaded("org/bad") is False


def test_damaged_index_does_not_break_the_list(stack):
    _model_with_index(stack, "org/bad", b"[]")
    _model_with_index(stack, "org/good", _idx({"w": "a.safetensors"}))
    resp = stack.get("/catalog")
    assert resp.status_code == 200, resp.text
    shown = {m["repo"]: m["downloaded"] for m in resp.json()["models"]}
    assert shown == {"org/bad": False, "org/good": True}


def test_complete_sharded_model_is_downloaded(stack):
    _model_with_index(stack, "org/ok", _idx({"x": "a.safetensors", "y": "b.safetensors"}),
                      shards=("a.safetensors", "b.safetensors"))
    assert catalog.is_downloaded("org/ok") is True
