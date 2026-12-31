"""HF hub snapshot downloader. Streams progress, locks per-repo."""
from __future__ import annotations

import json
import os
import shutil
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError
from huggingface_hub.utils import HfHubHTTPError

from llmw.catalog import (
    ModelEntry,
    is_downloaded,
    local_path_for,
    upsert,
)
from llmw.config import MODELS_DIR, ensure_dirs
from llmw.tokens import get_hf_token

_REPO_LOCKS: dict[str, threading.Lock] = {}
_REPO_LOCKS_GUARD = threading.Lock()


def _lock_for(repo: str) -> threading.Lock:
    with _REPO_LOCKS_GUARD:
        lock = _REPO_LOCKS.get(repo)
        if lock is None:
            lock = threading.Lock()
            _REPO_LOCKS[repo] = lock
        return lock


@contextmanager
def _hf_home_override() -> Iterator[None]:
    prev = os.environ.get("HF_HOME")
    os.environ["HF_HOME"] = str(MODELS_DIR)
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop("HF_HOME", None)
        else:
            os.environ["HF_HOME"] = prev


def hub_error(exc: HfHubHTTPError, repo: str) -> tuple[int, str]:
    """A Hub refusal as (HTTP status for our caller, one line of text)."""
    status = getattr(exc.response, "status_code", None)
    if isinstance(exc, GatedRepoError) or (status in (401, 403) and not isinstance(exc, RepositoryNotFoundError)):
        return 403, f"no access to {repo} on Hugging Face (gated or private)"
    if status == 404 or isinstance(exc, RepositoryNotFoundError):
        return 404, f"{repo} was not found on Hugging Face (or needs a token)"
    return 502, f"Hugging Face answered {status} for {repo}"


def fetch_repo_metadata(repo: str, revision: str = "main") -> dict[str, Any]:
    api = HfApi(token=get_hf_token())
    # files_metadata=True: without it every file size is None and the total is 0.
    info = api.model_info(repo, revision=revision, files_metadata=True)
    cfg: dict[str, Any] = {}
    tokenizer_cfg: dict[str, Any] = {}
    try:
        path = api.hf_hub_download(repo, "config.json", revision=revision, token=get_hf_token())
        cfg = json.loads(Path(path).read_text("utf-8"))
    except HfHubHTTPError:
        cfg = {}
    try:
        tpath = api.hf_hub_download(repo, "tokenizer_config.json", revision=revision, token=get_hf_token())
        tokenizer_cfg = json.loads(Path(tpath).read_text("utf-8"))
    except HfHubHTTPError:
        tokenizer_cfg = {}
    total_bytes = sum(getattr(f, "size", 0) or 0 for f in (info.siblings or []))
    return {
        "repo": repo,
        "revision": revision,
        "size_gb": round(total_bytes / 1024**3, 2),
        "config": cfg,
        "tokenizer_config": tokenizer_cfg,
        "tags": list(info.tags or []),
        "card_data": info.card_data.to_dict() if info.card_data else {},
    }


def derive_entry(repo: str, revision: str = "main") -> ModelEntry:
    """Inspect HF metadata and produce a ModelEntry without downloading."""
    import hashlib

    from llmw.catalog import _extract_moe, _infer_tool_parser_from_template

    meta = fetch_repo_metadata(repo, revision)
    cfg = meta["config"]
    tokenizer_cfg = meta.get("tokenizer_config") or {}
    quantization = None
    qcfg = cfg.get("quantization_config") or {}
    if isinstance(qcfg, dict):
        method = (qcfg.get("quant_method") or qcfg.get("method") or "").lower()
        if method:
            quantization = method
    if quantization is None:
        lowered = repo.lower()
        for tag in ("awq", "gptq", "fp8", "bnb-int4", "bnb-int8"):
            if tag in lowered:
                quantization = "bitsandbytes" if tag.startswith("bnb") else tag
                break
    archs = cfg.get("architectures") or [None]
    family = cfg.get("model_type") or archs[0]
    ctx = (
        cfg.get("max_position_embeddings")
        or cfg.get("seq_length")
        or cfg.get("model_max_length")
    )
    dtype = cfg.get("torch_dtype")
    is_moe, n_experts, n_active = _extract_moe(cfg)

    tool_parser = None
    chat_template_hash = None
    template = tokenizer_cfg.get("chat_template")
    if isinstance(template, list):
        first = next((t for t in template if isinstance(t, dict)), {})
        template = first.get("template")
    if template:
        chat_template_hash = hashlib.sha256(template.encode("utf-8")).hexdigest()[:12]
        tool_parser = _infer_tool_parser_from_template(template)

    return ModelEntry(
        repo=repo,
        revision=revision,
        quantization=quantization,
        dtype=dtype,
        family=family,
        context_length=int(ctx) if ctx else None,
        local_path=str(local_path_for(repo)),
        size_gb=meta["size_gb"],
        tool_call_parser=tool_parser,
        is_moe=is_moe,
        num_experts=n_experts,
        num_experts_per_tok=n_active,
        hf_tags=list(meta.get("tags") or []),
        chat_template_hash=chat_template_hash,
    )


def disk_free_gb(path: Path) -> float:
    path.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(path)
    return usage.free / 1024**3


def download(
    repo: str,
    revision: str = "main",
    progress: Callable[[str], None] | None = None,
) -> ModelEntry:
    """Download or refresh a repo. Idempotent; resumes interrupted pulls."""
    ensure_dirs()
    lock = _lock_for(repo)
    with lock:
        entry = derive_entry(repo, revision)
        target = local_path_for(repo)
        if entry.size_gb:
            free = disk_free_gb(target.parent)
            if entry.size_gb > free:
                raise RuntimeError(
                    f"Not enough disk: need {entry.size_gb:.1f} GB, free {free:.1f} GB at {target.parent}"
                )
        if progress:
            progress(f"Downloading {repo} (~{entry.size_gb or '?'} GB) to {target}")
        with _hf_home_override():
            snapshot_download(
                repo_id=repo,
                revision=revision,
                local_dir=str(target),
                token=get_hf_token(),
                allow_patterns=None,
                ignore_patterns=["*.msgpack", "*.h5", "*.ot", "flax_model.*"],
            )
        entry.local_path = str(target)
        upsert(entry)
        if progress:
            progress(f"Done: {repo}")
        return entry


def ensure_downloaded(repo: str, revision: str = "main", progress: Callable[[str], None] | None = None) -> ModelEntry:
    if is_downloaded(repo):
        existing = derive_entry(repo, revision)
        existing.local_path = str(local_path_for(repo))
        upsert(existing)
        if progress:
            progress(f"Already present: {repo}")
        return existing
    return download(repo, revision, progress)
