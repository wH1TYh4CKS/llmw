"""Backend routing — which engine serves a repo, and which backend owns the
currently-active model (single-active shared slot across engines)."""
from __future__ import annotations

from typing import Any

from llmw.backends.base import ActiveState, SubprocessBackend
from llmw.backends.llama_cpp import LlamaCppBackend
from llmw.backends.vllm import VllmBackend

__all__ = [
    "ActiveState",
    "LlamaCppBackend",
    "SubprocessBackend",
    "VllmBackend",
    "get_active_backend",
    "select_engine",
]


def select_engine(entry: Any, override: str | None = None) -> str:
    """Pick the serving engine for a repo: override wins and is validated
    against local artifacts; otherwise auto-detect (gguf → llama-cpp,
    safetensors/other → vllm)."""
    gguf = _has_gguf(entry)
    safetensors = _has_safetensors(entry)

    if override is not None:
        engine = override.lower()
        if engine == "auto":
            return _auto(gguf, safetensors)
        if engine not in ("vllm", "llama-cpp"):
            raise ValueError(f"unknown engine '{override}' (valid: auto, vllm, llama-cpp)")
        if engine == "llama-cpp" and not gguf:
            raise ValueError(f"engine 'llama-cpp' requires a local *.gguf; none found for {entry.repo}")
        if engine == "vllm" and gguf and not safetensors:
            raise ValueError(f"engine 'vllm' cannot serve GGUF-only repo {entry.repo} (use llama-cpp)")
        return engine

    if gguf:
        return "llama-cpp"
    return "vllm"


def _auto(gguf: bool, safetensors: bool) -> str:
    return "llama-cpp" if gguf else "vllm"


def _has_gguf(entry: Any) -> bool:
    path = entry.local_path
    if not path:
        return False
    return any(str(p).endswith(".gguf") for p in _listdir(path))


def _has_safetensors(entry: Any) -> bool:
    path = entry.local_path
    if not path:
        return False
    return any(str(p).endswith(".safetensors") for p in _listdir(path))


def _listdir(path: str):
    from pathlib import Path
    p = Path(path)
    if not p.is_dir():
        return []
    try:
        return [f for pattern in ("*.gguf", "*.safetensors") for f in p.rglob(pattern)]
    except OSError:
        return []


def get_active_backend(runtime: str = "python") -> SubprocessBackend | None:
    """Backend instance owning the currently-active model; None when idle."""
    backend = VllmBackend()
    state = backend._read_active()
    if state is None:
        return None
    if state.engine == "llama-cpp":
        return LlamaCppBackend(runtime=runtime)
    return backend


def backend_for_engine(engine: str, runtime: str = "python") -> SubprocessBackend:
    if engine == "llama-cpp":
        return LlamaCppBackend(runtime=runtime)
    if engine == "vllm":
        return VllmBackend()
    raise ValueError(f"unknown engine '{engine}' (valid: vllm, llama-cpp)")