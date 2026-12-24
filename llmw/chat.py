"""Streaming chat client for the local vLLM data plane.

One-shot: `llmw chat "your prompt"` → prints streamed tokens.
REPL:     `llmw chat`              → multi-turn loop, /reset /exit /system.

Talks directly to vLLM `:8000/v1/chat/completions` with SSE streaming.
Looks up the active model name from the admin daemon (or backend status).
"""
from __future__ import annotations

import json
import sys
import time
from typing import Any

import requests

from llmw.backends import get_active_backend
from llmw.client import AdminClient
from llmw.config import ADVERTISED_HOST, SERVE_PORT
from llmw.tokens import get_api_token, mask_text


def _running_repo(st: dict[str, Any]) -> str | None:
    """The served repo name when the backend reports running, else None."""
    repo = st.get("repo") if st.get("running") else None
    return repo if isinstance(repo, str) else None


def _active_repo(client: AdminClient | None) -> str | None:
    if client:
        try:
            st = client.status()
            return _running_repo(st) if st.get("healthy") is not False else None
        except Exception:
            return None
    from llmw.backends import get_active_backend
    backend = get_active_backend()
    st = backend.status() if backend else {"running": False}
    return _running_repo(st)


def _http_error_text(exc: requests.HTTPError, limit: int) -> str:
    """`<status> <body>` for an HTTPError, or its message when it has no response."""
    resp = exc.response
    if resp is None:
        return str(exc)
    return f"{resp.status_code} {mask_text(resp.text)[:limit]}"


def _vllm_base(host: str | None = None, port: int | None = None) -> str:
    return f"http://{host or '127.0.0.1'}:{port or SERVE_PORT}"


def _stream_chat(
    base: str, token: str, model: str, messages: list[dict],
    *, max_tokens: int = 1024, temperature: float = 0.7, hide_thinking: bool = True,
) -> str:
    """POST /v1/chat/completions with stream=true. Prints deltas as they arrive.
    Returns the full accumulated assistant message (visible content only)."""
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
    }
    if hide_thinking:
        # Qwen3 / Qwen3-Coder family honors this chat-template kwarg to skip
        # the reasoning preamble. Models that don't recognize it just ignore it.
        body["chat_template_kwargs"] = {"enable_thinking": False}

    r = requests.post(
        f"{base}/v1/chat/completions",
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        json=body, stream=True, timeout=300,
    )
    r.raise_for_status()
    full: list[str] = []
    # Belt-and-suspenders: even with enable_thinking=False, some Qwen variants
    # still emit `</think>` as a separator. If we see one before any visible
    # content, drop everything up to and including it.
    seen_close = False
    pending: list[str] = []
    for line in r.iter_lines(decode_unicode=True):
        if isinstance(line, bytes):
            line = line.decode("utf-8", "replace")
        if not line or not line.startswith("data: "):
            continue
        payload = line[6:]
        if payload.strip() == "[DONE]":
            break
        try:
            obj = json.loads(payload)
        except json.JSONDecodeError:
            continue
        choices = obj.get("choices") or []
        if not choices:
            continue
        delta = choices[0].get("delta") or {}
        chunk = delta.get("content") or ""
        if not chunk:
            continue
        full.append(chunk)
        if hide_thinking and not seen_close:
            pending.append(chunk)
            joined = "".join(pending)
            idx = joined.find("</think>")
            if idx >= 0:
                tail = joined[idx + len("</think>"):]
                tail = tail.lstrip("\n")
                if tail:
                    sys.stdout.write(tail)
                    sys.stdout.flush()
                seen_close = True
                pending = []
            elif len(joined) > 50_000:
                # Failsafe: never saw </think>, flush what we have.
                sys.stdout.write(joined)
                sys.stdout.flush()
                seen_close = True
                pending = []
        else:
            sys.stdout.write(chunk)
            sys.stdout.flush()
    if pending and not seen_close:
        # No </think> ever streamed — print everything (model didn't think).
        sys.stdout.write("".join(pending))
        sys.stdout.flush()
    sys.stdout.write("\n")
    sys.stdout.flush()
    return "".join(full)


def run_oneshot(
    prompt: str, *, system: str | None = None, max_tokens: int = 1024,
    temperature: float = 0.7, show_thinking: bool = False,
    base_url: str | None = None,
) -> int:
    client = AdminClient() if AdminClient().is_up() else None
    model = _active_repo(client)
    if not model:
        print("ERROR: no model is running. Start one with `llmw use <repo>`.", file=sys.stderr)
        return 1
    base = base_url or _vllm_base()
    token = get_api_token()
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    try:
        _stream_chat(base, token, model, messages,
                     max_tokens=max_tokens, temperature=temperature,
                     hide_thinking=not show_thinking)
        return 0
    except requests.HTTPError as exc:
        print(f"\nvLLM error: {_http_error_text(exc, 300)}", file=sys.stderr)
        return 1
    except requests.RequestException as exc:
        print(f"\nvLLM unreachable: {exc}", file=sys.stderr)
        print("Is the model loaded? Try `llmw status`. If healthy=false, wait for it to finish loading.", file=sys.stderr)
        return 1


def run_repl(
    *, system: str | None = None, max_tokens: int = 1024, temperature: float = 0.7,
    show_thinking: bool = False, base_url: str | None = None,
) -> int:
    client = AdminClient() if AdminClient().is_up() else None
    model = _active_repo(client)
    if not model:
        print("ERROR: no model is running. Start one with `llmw use <repo>`.", file=sys.stderr)
        return 1
    base = base_url or _vllm_base()
    token = get_api_token()
    messages: list[dict] = []
    if system:
        messages.append({"role": "system", "content": system})

    print(f"# llmw chat — model: {model}")
    print("# commands: /reset  /system <prompt>  /thinking  /exit   (Ctrl-D also exits)")
    print()
    while True:
        try:
            user = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not user:
            continue
        if user == "/exit" or user == "/quit":
            return 0
        if user == "/reset":
            messages = [m for m in messages if m["role"] == "system"]
            print("(history cleared)")
            continue
        if user == "/thinking":
            show_thinking = not show_thinking
            print(f"(thinking traces {'shown' if show_thinking else 'hidden'})")
            continue
        if user.startswith("/system "):
            sys_prompt = user[len("/system "):].strip()
            messages = [{"role": "system", "content": sys_prompt}] + [
                m for m in messages if m["role"] != "system"
            ]
            print(f"(system prompt set: {sys_prompt[:80]}...)")
            continue
        messages.append({"role": "user", "content": user})
        sys.stdout.write("ai> ")
        sys.stdout.flush()
        try:
            reply = _stream_chat(
                base, token, model, messages,
                max_tokens=max_tokens, temperature=temperature,
                hide_thinking=not show_thinking,
            )
        except requests.HTTPError as exc:
            print(f"\nvLLM error: {_http_error_text(exc, 200)}", file=sys.stderr)
            messages.pop()
            continue
        except requests.RequestException as exc:
            print(f"\nvLLM unreachable: {exc}", file=sys.stderr)
            messages.pop()
            continue
        messages.append({"role": "assistant", "content": reply})
