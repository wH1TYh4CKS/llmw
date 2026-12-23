"""An interrupted download is not a finished one, and the disk check needs sizes."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from llmw import catalog, downloader


@pytest.fixture
def models_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(catalog, "MODELS_DIR", tmp_path)
    return tmp_path


def _repo_dir(models_dir, repo="org/model"):
    d = models_dir / repo.replace("/", "__")
    d.mkdir()
    return d


def test_config_only_folder_is_not_downloaded(models_dir):
    d = _repo_dir(models_dir)
    (d / "config.json").write_text("{}", encoding="utf-8")
    (d / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors",
                                   "b": "model-00002-of-00002.safetensors"}}),
        encoding="utf-8")
    (d / "model-00001-of-00002.safetensors").write_bytes(b"x")
    assert catalog.is_downloaded("org/model") is False


def test_incomplete_marker_means_not_downloaded(models_dir):
    d = _repo_dir(models_dir)
    (d / "config.json").write_text("{}", encoding="utf-8")
    (d / "model.safetensors").write_bytes(b"x")
    cache = d / ".cache" / "huggingface" / "download"
    cache.mkdir(parents=True)
    (cache / "model.safetensors.abc.incomplete").write_bytes(b"x")
    assert catalog.is_downloaded("org/model") is False


def test_complete_folder_is_downloaded(models_dir):
    d = _repo_dir(models_dir)
    (d / "config.json").write_text("{}", encoding="utf-8")
    (d / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "m-1.safetensors"}}), encoding="utf-8")
    (d / "m-1.safetensors").write_bytes(b"x")
    assert catalog.is_downloaded("org/model") is True


def test_pull_resumes_a_partial_folder(models_dir, monkeypatch):
    d = _repo_dir(models_dir)
    (d / "config.json").write_text("{}", encoding="utf-8")
    (d / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "m-1.safetensors"}}), encoding="utf-8")
    calls = []
    monkeypatch.setattr(downloader, "snapshot_download", lambda **kw: calls.append(kw))
    monkeypatch.setattr(downloader, "derive_entry",
                        lambda repo, revision="main": catalog.ModelEntry(repo=repo, size_gb=0.0))
    monkeypatch.setattr(downloader, "upsert", lambda entry: None)
    downloader.ensure_downloaded("org/model")
    assert len(calls) == 1


def test_metadata_request_asks_for_file_sizes(monkeypatch, tmp_path):
    seen = {}
    cfg = tmp_path / "c.json"
    cfg.write_text("{}", encoding="utf-8")

    class FakeApi:
        def __init__(self, token=None):
            pass

        def model_info(self, repo, **kw):
            seen.update(kw)
            return SimpleNamespace(siblings=[SimpleNamespace(size=2 * 1024**3)], tags=[], card_data=None)

        def hf_hub_download(self, *a, **kw):
            return str(cfg)

    monkeypatch.setattr(downloader, "HfApi", FakeApi)
    meta = downloader.fetch_repo_metadata("org/model")
    assert seen.get("files_metadata") is True
    assert meta["size_gb"] == 2.0
