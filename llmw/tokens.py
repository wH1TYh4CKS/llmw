"""API token + HF token storage.

API token format: sk-llmw-<32 urlsafe chars>. One token, regenerable. Stored
in DATA_DIR/api_token, mode 0o600. HF token at ~/.llm_manager_hf_token (kept
compatible with the old llm_manager for easy migration).
"""
from __future__ import annotations

import secrets
from pathlib import Path

from llmw.config import API_TOKEN_PATH, HF_TOKEN_PATH, ensure_dirs


def _read(path: Path) -> str | None:
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8").strip()
    return text or None


def _write(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value + "\n", encoding="utf-8")
    path.chmod(0o600)


def get_api_token(create_if_missing: bool = True) -> str:
    ensure_dirs()
    existing = _read(API_TOKEN_PATH)
    if existing:
        return existing
    if not create_if_missing:
        raise FileNotFoundError(API_TOKEN_PATH)
    return rotate_api_token()


def rotate_api_token() -> str:
    token = f"sk-llmw-{secrets.token_urlsafe(24)}"
    _write(API_TOKEN_PATH, token)
    return token


def get_hf_token() -> str | None:
    return _read(HF_TOKEN_PATH)


def set_hf_token(value: str) -> None:
    _write(HF_TOKEN_PATH, value.strip())
