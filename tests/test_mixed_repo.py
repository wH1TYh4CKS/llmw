"""A model folder that holds both GGUF and safetensors weights can be served by either engine."""
from __future__ import annotations

import pytest

from llmw import cli
from llmw.backends import select_engine
from llmw.catalog import ModelEntry
from tests._stack import Stack


def entry(tmp_path, *files) -> ModelEntry:
    for name in files:
        (tmp_path / name).write_bytes(b"x")
    return ModelEntry(repo="org/mixed", local_path=str(tmp_path))


def test_vllm_can_be_chosen_for_a_folder_with_both(tmp_path):
    assert select_engine(entry(tmp_path, "model.gguf", "model.safetensors"), "vllm") == "vllm"


def test_the_automatic_choice_for_a_folder_with_both_stays_llama_cpp(tmp_path):
    mixed = entry(tmp_path, "model.gguf", "model.safetensors")
    assert select_engine(mixed) == select_engine(mixed, "auto") == "llama-cpp"


def test_vllm_is_still_refused_for_gguf_only(tmp_path):
    with pytest.raises(ValueError, match="GGUF-only"):
        select_engine(entry(tmp_path, "model.gguf"), "vllm")


def test_use_with_engine_vllm_on_a_folder_with_both(monkeypatch, capsys, tmp_path):
    stack = Stack(monkeypatch, tmp_path)
    repo = stack.vllm_model()
    (stack.models / repo.replace("/", "__") / "extra.gguf").write_bytes(b"x")
    assert cli.main(["use", repo, "--engine", "vllm", "--dry-run"]) == 0
    assert '"engine": "vllm"' in capsys.readouterr().out
