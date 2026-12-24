"""API token + HF token storage.

API token format: sk-llmw-<32 urlsafe chars>. One token, regenerable. Stored
in DATA_DIR/api_token, mode 0o600. HF token at ~/.llm_manager_hf_token (kept
compatible with the old llm_manager for easy migration).
"""
from __future__ import annotations

import codecs
import hmac
import os
import re
import secrets
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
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


MASK = "***"
_KEY_FLAGS = ("--api-key", "--api_key")
_KEY_ENV = ("VLLM_API_KEY", "LLAMA_API_KEY")


def token_matches(given: str) -> bool:
    """Constant-time comparison with the stored token."""
    expected = get_api_token()
    return bool(expected) and hmac.compare_digest(
        given.encode("utf-8", "surrogatepass"), expected.encode("utf-8"))


def mask_args(args: Iterable[str]) -> list[str]:
    """A launch command for files, answers and screens: the value after an API key flag is replaced."""
    out: list[str] = []
    hide = False
    for arg in map(str, args):
        if hide:
            out.append(MASK)
            hide = False
        elif arg in _KEY_FLAGS:
            out.append(arg)
            hide = True
        elif arg.startswith(tuple(f"{flag}=" for flag in _KEY_FLAGS)):
            out.append(f"{arg.split('=', 1)[0]}={MASK}")
        else:
            out.append(arg)
    return out


def mask_env(env: Mapping[str, str] | None) -> dict[str, str]:
    return {k: MASK if k in _KEY_ENV else v for k, v in (env or {}).items()}


_KEY_PREFIX = "sk-llmw-"
_KEY_SHAPE = re.compile(_KEY_PREFIX + r"[A-Za-z0-9_-]+")  # also a key from before a rotate, or half of one
_KEY_AT_END = re.compile(_KEY_PREFIX + r"[A-Za-z0-9_-]*\Z")


def mask_text(text: str) -> str:
    """Log text for screens and answers: the stored token and every llmw key is replaced."""
    token = _read(API_TOKEN_PATH)  # never creates one: there is nothing to hide then
    return _KEY_SHAPE.sub(MASK, text.replace(token, MASK) if token else text)


def _unfinished(text: str, token: str) -> int:
    """How many characters at the end of `text` may be a key that is not whole yet."""
    match = _KEY_AT_END.search(text)
    if match:
        return len(match.group())
    return max((n for word in (token, _KEY_PREFIX) for n in range(1, min(len(word), len(text) + 1))
                if text.endswith(word[:n])), default=0)


def follow_masked(path: Path, tail_bytes: int = 50_000, sleep: Callable[[float], None] = time.sleep) -> Iterator[str]:
    """Like `tail -f`, with keys replaced as in `mask_text`. A key that arrives in two reads is held back until it is whole."""
    token = get_api_token()
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    held = ""
    with open(path, "rb") as f:
        size = os.fstat(f.fileno()).st_size
        if size > tail_bytes:
            f.seek(size - tail_bytes)
            f.readline()  # the first line may begin in the middle of a token
        while True:
            chunk = f.read(65_536)
            if not chunk:
                sleep(0.5)
                continue
            held = (held + decoder.decode(chunk)).replace(token, MASK)
            keep = _unfinished(held, token)
            out, held = held[:len(held) - keep], held[len(held) - keep:]
            if out:
                yield _KEY_SHAPE.sub(MASK, out)


def open_private(path: Path):
    """A log file only its owner can read; a server may print its key."""
    return open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600), "ab", buffering=0)
