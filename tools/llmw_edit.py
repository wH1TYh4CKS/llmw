#!/usr/bin/env python3
"""llmw-edit — supervised code-edit wrapper around the local vLLM model.

Usage:
    llmw-edit -f path/to/file.py -p "add --dry-run flag to cmd_use"
    llmw-edit -f a.py -f b.py --format diff -p - < intent.txt
    llmw-edit -f a.py -p "rename foo to bar" --format snippet

Pattern: caller (Claude or human) supplies file context + edit intent.
Wrapper POSTs to local vLLM (Qwen3-Coder-Next or whatever active model),
strips markdown fences from the response, prints cleaned output to stdout.

Every call is logged to /tmp/llmw_edit-<ts>.json for audit.

The wrapper does NOT apply edits. Caller is responsible for parsing the
output and applying via Edit tool (or `patch` / `git apply --recount`).
This keeps a human/orchestrator in the loop — local 4-bit models drift
on indentation and hallucinate hunk line numbers, so blind apply is unsafe.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
import urllib.error
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llmw_roles  # noqa: E402  (lives beside this script, not on the path)


SYSTEM_PROMPT_DIFF = (
    "You are a precise Python code editor. Output ONLY a unified diff. "
    "No prose, no markdown fences, no explanation. Use exactly one diff "
    "per file. Do not invent unchanged context lines. Hunk @@ line numbers "
    "may be approximate; the recipient will re-anchor."
)

SYSTEM_PROMPT_SNIPPET = (
    "You are a precise Python code editor. Output ONLY the edited code "
    "block(s) verbatim — no prose, no markdown fences, no explanation. "
    "For each edit, emit a header line `=== FILE: <path> ===` followed by "
    "the exact replacement block, ending with `=== END ===` on its own line."
)

SYSTEM_PROMPT_RAW = (
    "You are a precise code assistant. Be terse. Answer the question "
    "directly. No filler, no apologies. Code blocks unchanged."
)

FENCE_RE = re.compile(r"^```[a-zA-Z0-9_+-]*\s*$|^```\s*$", re.M)


def strip_fences(text: str) -> str:
    """Remove leading/trailing markdown fences and any solitary fence lines."""
    return FENCE_RE.sub("", text).strip("\n")


def llmw_active_model() -> str | None:
    try:
        r = subprocess.run(
            ["llmw", "status"], capture_output=True, text=True, timeout=5,
        )
        data = json.loads(r.stdout)
        return data.get("repo") if data.get("running") else None
    except (subprocess.SubprocessError, json.JSONDecodeError, FileNotFoundError):
        return None


def llmw_api_token() -> str | None:
    try:
        r = subprocess.run(
            ["llmw", "token", "show"], capture_output=True, text=True, timeout=5,
        )
        tok = r.stdout.strip()
        return tok or None
    except (subprocess.SubprocessError, FileNotFoundError):
        return None


def build_messages(
    fmt: str, intent: str, files: list[Path], extra_context: str | None,
) -> list[dict]:
    if fmt == "diff":
        system = SYSTEM_PROMPT_DIFF
    elif fmt == "snippet":
        system = SYSTEM_PROMPT_SNIPPET
    else:
        system = SYSTEM_PROMPT_RAW

    parts: list[str] = []
    for f in files:
        try:
            body = f.read_text("utf-8")
        except OSError as exc:
            print(f"warn: cannot read {f}: {exc}", file=sys.stderr)
            continue
        parts.append(f"FILE: {f}\n```\n{body}\n```")
    if extra_context:
        parts.append(f"CONTEXT:\n{extra_context}")
    parts.append(f"INTENT:\n{intent}")
    if fmt == "diff":
        parts.append(
            "Output a unified diff applying the intent. One diff per file. "
            "No markdown fences. No commentary."
        )
    elif fmt == "snippet":
        parts.append(
            "Output the edited block(s) using `=== FILE: ===` / `=== END ===` "
            "delimiters. No markdown fences."
        )

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


def post(base_url: str, api_key: str, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(
        url=f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser(
        prog="llmw-edit",
        description="Supervised code-edit wrapper around local vLLM.",
    )
    ap.add_argument("-f", "--file", action="append", default=[], type=Path,
                    help="file to include as context (repeatable)")
    ap.add_argument("-p", "--prompt", default="-",
                    help="edit intent; use '-' to read from stdin (default)")
    ap.add_argument("-c", "--context", default=None,
                    help="extra free-text context to inject")
    ap.add_argument("--format", choices=["diff", "snippet", "raw"], default="diff",
                    help="response format hint (default: diff)")
    ap.add_argument("--role", default="edit",
                    help="role from .llmw.toml / ~/.config/llmw/roles.toml; "
                         "its model is served before the call (default: edit)")
    ap.add_argument("--no-swap", action="store_true",
                    help="fail instead of swapping the served model")
    ap.add_argument("--show-role", action="store_true",
                    help="print the resolved role and exit without calling")
    ap.add_argument("--model", default=None,
                    help="override model id, skipping role resolution entirely")
    ap.add_argument("--base", default=None,
                    help="vLLM base URL (default: from `llmw env`)")
    ap.add_argument("--api-key", default=None,
                    help="API key (default: llmw token show)")
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--log-dir", default="/tmp",
                    help="where to write request/response audit logs")
    ap.add_argument("--no-strip", action="store_true",
                    help="do not strip markdown fences from response")
    ap.add_argument("--raw-response", action="store_true",
                    help="print full JSON response instead of content")
    args = ap.parse_args()

    role = None
    if not args.model:
        try:
            role = llmw_roles.resolve(args.role)
        except llmw_roles.RoleError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    if args.show_role:
        print(json.dumps({
            "role": args.role, "model": role.model if role else args.model,
            "think": role.think if role else None,
            "launch": role.launch if role else [],
            "source": role.source if role else "--model",
        }, indent=2))
        return 0

    if args.prompt == "-":
        intent = sys.stdin.read().strip()
    else:
        is_file = False
        if len(args.prompt) < 4096:
            try:
                is_file = Path(args.prompt).is_file()
            except OSError:
                is_file = False
        if is_file:
            intent = Path(args.prompt).read_text("utf-8").strip()
        else:
            intent = args.prompt.strip()
    if not intent:
        print("error: empty intent (pass via -p or stdin)", file=sys.stderr)
        return 2

    for f in args.file:
        if not f.is_file():
            print(f"error: missing file {f}", file=sys.stderr)
            return 2

    if role:
        try:
            llmw_roles.ensure_served(role, allow_swap=not args.no_swap)
        except llmw_roles.RoleError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

    model = args.model or llmw_active_model()
    if not model:
        print("error: no model id given and no active llmw model — "
              "pass --model <repo> or run `llmw use <repo>` first",
              file=sys.stderr)
        return 2

    base = args.base
    api_key = args.api_key
    if not base or not api_key:
        try:
            env_base, env_key = llmw_roles.endpoint()
        except llmw_roles.RoleError:
            env_base, env_key = "http://127.0.0.1:8000/v1", None
        base = base or env_base
        api_key = api_key or env_key
    api_key = api_key or llmw_api_token() or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("error: no API key — pass --api-key or set OPENAI_API_KEY",
              file=sys.stderr)
        return 2

    messages = build_messages(args.format, intent, args.file, args.context)
    temperature = args.temperature if args.temperature is not None else (
        role.temperature if role else 0.1)
    max_tokens = args.max_tokens if args.max_tokens is not None else (
        role.max_tokens if role else 4096)
    body = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
        **(role.request_extras() if role else {}),
    }

    started = time.time()
    try:
        resp = post(base, api_key, body, args.timeout)
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        print(f"http {exc.code}: {err_body}", file=sys.stderr)
        return 1
    except urllib.error.URLError as exc:
        print(f"transport: {exc}", file=sys.stderr)
        return 1
    elapsed = time.time() - started

    log_path = Path(args.log_dir) / f"llmw_edit-{int(started)}.json"
    try:
        log_path.write_text(
            json.dumps({
                "ts": started,
                "elapsed_s": round(elapsed, 2),
                "request": body,
                "response": resp,
            }, indent=2),
            encoding="utf-8",
        )
        print(f"# log: {log_path}", file=sys.stderr)
    except OSError as exc:
        print(f"warn: could not write log {log_path}: {exc}", file=sys.stderr)

    if args.raw_response:
        json.dump(resp, sys.stdout, indent=2)
        sys.stdout.write("\n")
        return 0

    try:
        message = resp["choices"][0]["message"]
        content = message.get("content") or ""
    except (KeyError, IndexError, TypeError):
        print("error: response missing choices[0].message.content",
              file=sys.stderr)
        print(json.dumps(resp, indent=2), file=sys.stderr)
        return 1
    if not content.strip():
        # A thinking model that ran out of budget mid-deliberation returns an
        # empty answer with a full reasoning field. Saying so beats "empty
        # response", because the fix is a bigger budget or `think = false`.
        thinking = message.get("reasoning") or message.get("reasoning_content") or ""
        if thinking:
            print(f"error: model spent the whole budget thinking "
                  f"({len(thinking)} chars) and produced no answer — raise "
                  f"--max-tokens or set `think = false` for this role",
                  file=sys.stderr)
            return 2
        print("error: empty model response", file=sys.stderr)
        return 2

    out = content if args.no_strip else strip_fences(content)
    usage = resp.get("usage") or {}
    p_in = usage.get("prompt_tokens", 0)
    p_out = usage.get("completion_tokens", 0)
    print(f"# model={model} tokens={p_in}/{p_out} elapsed={elapsed:.1f}s",
          file=sys.stderr)
    sys.stdout.write(out)
    if not out.endswith("\n"):
        sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
