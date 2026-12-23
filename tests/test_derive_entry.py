"""derive_entry must tolerate configs with no usable architecture."""

from llmw import downloader


def _meta(cfg):
    return {
        "repo": "org/model",
        "revision": "main",
        "size_gb": 1.0,
        "config": cfg,
        "tokenizer_config": {},
        "tags": [],
        "card_data": {},
    }


def test_empty_architectures_list(monkeypatch):
    monkeypatch.setattr(downloader, "fetch_repo_metadata", lambda r, rev="main": _meta({"architectures": []}))
    assert downloader.derive_entry("org/model").family is None


def test_null_architectures(monkeypatch):
    monkeypatch.setattr(downloader, "fetch_repo_metadata", lambda r, rev="main": _meta({"architectures": None}))
    assert downloader.derive_entry("org/model").family is None


def test_architectures_still_used(monkeypatch):
    monkeypatch.setattr(downloader, "fetch_repo_metadata", lambda r, rev="main": _meta({"architectures": ["LlamaForCausalLM"]}))
    assert downloader.derive_entry("org/model").family == "LlamaForCausalLM"
