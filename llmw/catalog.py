"""Model catalog — JSON registry of locally-known models.

Each entry keyed by HF repo id. Catalog is the authoritative record of what
this workflow knows about; the filesystem under MODELS_DIR is the ground
truth for what's actually downloaded.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
import threading
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from llmw.config import CATALOG_PATH, MODELS_DIR, ensure_dirs
from llmw.tokens import mask_args

_LOCK = threading.Lock()


@dataclass
class ModelEntry:
    repo: str
    revision: str = "main"
    quantization: str | None = None
    dtype: str | None = None
    family: str | None = None
    context_length: int | None = None
    local_path: str | None = None
    size_gb: float | None = None
    notes: str | None = None
    last_launch_args: list[str] = field(default_factory=list)
    added_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    last_used_at: str | None = None
    tool_call_parser: str | None = None
    is_moe: bool = False
    num_experts: int | None = None
    num_experts_per_tok: int | None = None
    hf_tags: list[str] = field(default_factory=list)
    chat_template_hash: str | None = None
    runtime: str | None = None
    launch_profile: str | None = None
    binary: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["last_launch_args"] = mask_args(self.last_launch_args)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelEntry:
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})


def _load_raw(keep_bad: bool = False) -> dict[str, dict[str, Any]]:
    if not CATALOG_PATH.is_file():
        return {}
    try:
        return json.loads(CATALOG_PATH.read_text("utf-8"))
    except json.JSONDecodeError:
        if keep_bad:  # a dry run moves nothing
            return {}
        backup = CATALOG_PATH.with_suffix(".json.bak")
        CATALOG_PATH.rename(backup)
        return {}


def _save_raw(data: dict[str, dict[str, Any]]) -> None:
    ensure_dirs()
    for entry in data.values():  # a catalog written by an older version may still hold a key
        if isinstance(entry, dict) and entry.get("last_launch_args"):
            entry["last_launch_args"] = mask_args(entry["last_launch_args"])
    fd, tmp = tempfile.mkstemp(prefix="catalog.", suffix=".json", dir=str(CATALOG_PATH.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, sort_keys=True)
        os.replace(tmp, CATALOG_PATH)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def list_entries() -> list[ModelEntry]:
    with _LOCK:
        raw = _load_raw()
    return [ModelEntry.from_dict(v) for v in raw.values()]


def get(repo: str, keep_bad: bool = False) -> ModelEntry | None:
    with _LOCK:
        raw = _load_raw(keep_bad)
    data = raw.get(repo)
    return ModelEntry.from_dict(data) if data else None


def upsert(entry: ModelEntry) -> ModelEntry:
    with _LOCK:
        raw = _load_raw()
        raw[entry.repo] = entry.to_dict()
        _save_raw(raw)
    return entry


def remove(repo: str) -> bool:
    with _LOCK:
        raw = _load_raw()
        if repo not in raw:
            return False
        del raw[repo]
        _save_raw(raw)
    return True


def touch_last_used(repo: str, args: Iterable[str] | None = None) -> None:
    with _LOCK:
        raw = _load_raw()
        if repo not in raw:
            return
        raw[repo]["last_used_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        if args is not None:
            raw[repo]["last_launch_args"] = mask_args(args)
        _save_raw(raw)


_REPO = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]{0,95}(?:/[A-Za-z0-9_][A-Za-z0-9._-]{0,95})?")


def local_path_for(repo: str) -> Path:
    """Where a repo's snapshot lives on disk (independent of catalog)."""
    if not _REPO.fullmatch(repo):
        raise ValueError(f"not a model name: {repo[:80]!r}")
    safe = repo.replace("/", "__")
    return MODELS_DIR / safe


def is_downloaded(repo: str) -> bool:
    try:
        path = local_path_for(repo)
    except ValueError:
        return False
    if not path.is_dir():
        return False
    # config.json lands first, so its presence proves nothing about the weights.
    # An interrupted pull leaves *.incomplete files, or missing shards.
    if any((path / ".cache" / "huggingface" / "download").glob("*.incomplete")):
        return False
    index = path / "model.safetensors.index.json"
    if index.is_file():
        try:
            shards = set(json.loads(index.read_text("utf-8"))["weight_map"].values())
        except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
            return False
        return bool(shards) and all(
            isinstance(name, str) and Path(name).name == name and (path / name).is_file() for name in shards)
    return (path / "config.json").is_file() or any(path.glob("*.safetensors")) or any(path.glob("*.gguf"))


def resolve_gguf(snapshot_dir: Path | str, quant: str | None = None) -> Path:
    """Pick the GGUF file to load from a snapshot directory.

    Filters by the quant substring when given; for sharded sets returns the
    first shard (llama.cpp pulls the rest). Raises on zero or ambiguous matches.
    """
    path = Path(snapshot_dir)
    matches = sorted(
        p for p in path.rglob("*.gguf")
        if (not quant or quant.lower() in p.name.lower())
        and p.is_file()
    )
    if not matches:
        raise FileNotFoundError(f"no *.gguf found in {path}" + (f" matching quant '{quant}'" if quant else ""))
    if quant:
        unsharded = [p for p in matches if "-of-" not in p.name]
        if unsharded:
            if len(unsharded) > 1:
                raise ValueError(
                    f"ambiguous GGUF match for quant '{quant}' in {path}: "
                    + ", ".join(p.name for p in unsharded)
                )
            return unsharded[0]
        shards = [p for p in matches if "-of-" in p.name]
        if shards:
            first = [p for p in shards if p.name.split("-")[-3] == "00001"]
            if first:
                return first[0]
    if len(matches) == 1:
        return matches[0]
    shards = [p for p in matches if "-of-" in p.name]
    if len(shards) == len(matches):
        first = [p for p in shards if p.name.split("-")[-3] == "00001"]
        if first:
            return first[0]
    raise ValueError(
        f"ambiguous GGUF match in {path}: " + ", ".join(p.name for p in matches)
    )


def _disk_size_gb(path: Path) -> float:
    total = 0
    for p in path.rglob("*"):
        try:
            if p.is_file():
                total += p.stat().st_size
        except OSError:
            continue
    return round(total / (1024 ** 3), 2)


def _read_local_config(path: Path) -> dict[str, Any]:
    cfg_path = path / "config.json"
    if not cfg_path.is_file():
        return {}
    try:
        return json.loads(cfg_path.read_text("utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _read_local_tokenizer_config(path: Path) -> dict[str, Any]:
    tcfg = path / "tokenizer_config.json"
    if not tcfg.is_file():
        return {}
    try:
        return json.loads(tcfg.read_text("utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


_TOOL_TEMPLATE_MARKERS: list[tuple[str, str]] = [
    # Order matters — most specific first.
    ("qwen3_coder", "<tool_call>"),
    ("qwen3_coder", "qwen3"),
    ("llama3_json", "<|python_tag|>"),
    ("mistral", "[TOOL_CALLS]"),
    ("hermes", "tool_calls"),
    ("phi3", "<|tool|>"),
    ("granite", "<|tool_call|>"),
]


def _infer_tool_parser_from_template(template: str | None) -> str | None:
    if not template or not isinstance(template, str):
        return None
    low = template.lower()
    for parser, marker in _TOOL_TEMPLATE_MARKERS:
        if marker.lower() in low:
            return parser
    return None


def _extract_moe(cfg: dict[str, Any]) -> tuple[bool, int | None, int | None]:
    """Detect MoE structure from HF config.json. Returns (is_moe, n_experts, n_active)."""
    if not cfg:
        return (False, None, None)
    n_experts = (
        cfg.get("num_local_experts")
        or cfg.get("num_experts")
        or cfg.get("n_routed_experts")
        or cfg.get("moe_num_experts")
    )
    n_active = (
        cfg.get("num_experts_per_tok")
        or cfg.get("num_experts_per_token")
        or cfg.get("moe_topk")
        or cfg.get("moe_k")
    )
    mtype = (cfg.get("model_type") or "").lower()
    archs = cfg.get("architectures") or []
    arch_blob = " ".join(str(a).lower() for a in archs)
    is_moe = bool(n_experts) or "moe" in mtype or "moe" in arch_blob or "mixtral" in mtype
    return (
        is_moe,
        int(n_experts) if isinstance(n_experts, (int, float)) else None,
        int(n_active) if isinstance(n_active, (int, float)) else None,
    )


def refresh_entry(repo: str, save: bool = True) -> ModelEntry | None:
    """Re-derive size_gb / context_length / quantization / dtype / MoE / tool
    parser from the local snapshot. Used to fix stale catalog entries where
    HF metadata at pull time was missing (size 0, ctx None)."""
    import hashlib

    entry = get(repo, keep_bad=not save)
    if entry is None:
        return None
    try:
        path = local_path_for(repo)
    except ValueError:
        return entry
    if not path.is_dir():
        return entry
    cfg = _read_local_config(path)
    if cfg:
        qcfg = cfg.get("quantization_config") or {}
        if isinstance(qcfg, dict):
            method = (qcfg.get("quant_method") or qcfg.get("method") or "").lower()
            if method and not entry.quantization:
                entry.quantization = method
        archs = cfg.get("architectures") or [None]
        entry.family = cfg.get("model_type") or (archs[0] if archs else None) or entry.family
        ctx = (
            cfg.get("max_position_embeddings")
            or cfg.get("seq_length")
            or cfg.get("model_max_length")
        )
        if ctx and not entry.context_length:
            entry.context_length = int(ctx)
        dtype = cfg.get("torch_dtype")
        if dtype and not entry.dtype:
            entry.dtype = dtype
        is_moe, n_experts, n_active = _extract_moe(cfg)
        entry.is_moe = is_moe
        if n_experts is not None:
            entry.num_experts = n_experts
        if n_active is not None:
            entry.num_experts_per_tok = n_active

    tcfg = _read_local_tokenizer_config(path)
    if tcfg:
        template = tcfg.get("chat_template")
        if isinstance(template, list):
            # newer HF format: list of {name, template}; default first.
            first = next((t for t in template if isinstance(t, dict)), {})
            template = first.get("template")
        if template:
            entry.chat_template_hash = hashlib.sha256(template.encode("utf-8")).hexdigest()[:12]
            inferred = _infer_tool_parser_from_template(template)
            if inferred and not entry.tool_call_parser:
                entry.tool_call_parser = inferred

    if not entry.size_gb:
        entry.size_gb = _disk_size_gb(path)
    entry.local_path = str(path)
    if save:
        upsert(entry)
    return entry


def refresh_all() -> list[ModelEntry]:
    return [e for e in (refresh_entry(r.repo) for r in list_entries()) if e is not None]
