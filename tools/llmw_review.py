#!/usr/bin/env python3
"""llmw-review — local-model bug sweep over files or a diff.

Companion to `llmw-edit`. Same role machinery: it asks for the `review` role,
`llmw_roles` puts that model in front of it, and the call runs with the role's
thinking setting. On this rig that means Laguna with thinking on, which found
every planted crash and silent-wrong-answer defect with no false positives —
whereas the same model with thinking off scored 5/7. The pairing matters, which
is exactly why it lives in config rather than in a habit.

    llmw-review -f benchmark/full_flow.py
    git diff | llmw-review --diff -
    llmw-review -f a.py -f b.py --focus "concurrency"

Findings only. It does not edit, and it does not apply anything.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llmw_roles  # noqa: E402  (lives beside this script, not on the path)

SYSTEM = (
    "You are a code reviewer. Report only real defects: crashes, data "
    "corruption, resource leaks, and silently wrong answers. Do not report "
    "style preferences. Do not rewrite the code. Output ONLY the list."
)

FORMAT = (
    "Report every defect you find, most severe first, one line each, exactly "
    "this format:\n\n"
    "LINE <n> | <HIGH|MED|LOW> | <what is wrong> | <the fix>\n"
)


def numbered(path: Path) -> str:
    """File contents with line numbers, so a finding can cite one."""
    lines = path.read_text("utf-8").splitlines()
    body = "\n".join(f"{i:>3}  {line}" for i, line in enumerate(lines, 1))
    return f"FILE: {path}\n```python\n{body}\n```"


def build_prompt(files: list[Path], diff: str | None, focus: str | None) -> str:
    parts = []
    if diff:
        parts.append(f"Review this diff.\n\n```diff\n{diff}\n```")
    for path in files:
        parts.append(numbered(path))
    if focus:
        parts.append(f"Pay particular attention to: {focus}")
    parts.append(FORMAT)
    return "\n\n".join(parts)


def post(base: str, key: str, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(
        f"{base.rstrip('/')}/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {key}"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def findings(answer: str) -> list[str]:
    """The lines that actually are findings, in the order reported."""
    return [ln.strip() for ln in answer.splitlines()
            if re.match(r"^\s*(?:\d+[.)]\s*)?LINE\s+\d+", ln, re.I)]


def cited_line(finding: str) -> int:
    m = re.search(r"LINE\s+(\d+)", finding, re.I)
    return int(m.group(1)) if m else -1


def merge(passes: list[list[str]]) -> list[tuple[int, str, int]]:
    """Union the findings across passes, with how many passes agreed.

    One sweep is a sample, not a verdict: the same file, same seed, same
    temperature returned 5/7, 6/7 and 6/7 of the planted defects on three
    consecutive runs, because the model's template engages thinking
    non-deterministically. Unioning recovers what a single pass drops, and the
    agreement count says which findings to trust first.
    """
    best: dict[int, tuple[str, int]] = {}
    for found in passes:
        seen_here = set()
        for item in found:
            line = cited_line(item)
            if line in seen_here:
                continue
            seen_here.add(line)
            text, count = best.get(line, (item, 0))
            # Keep the longest phrasing — the terse one usually drops the fix.
            best[line] = (max(text, item, key=len), count + 1)
    return sorted(((line, text, count) for line, (text, count) in best.items()),
                  key=lambda r: (-r[2], r[0]))


def main() -> int:
    ap = argparse.ArgumentParser(prog="llmw-review",
                                 description="Local-model bug sweep.")
    ap.add_argument("-f", "--file", action="append", default=[], type=Path,
                    help="file to review (repeatable)")
    ap.add_argument("--diff", default=None,
                    help="review a diff; '-' reads stdin")
    ap.add_argument("--focus", default=None,
                    help="extra emphasis for the reviewer")
    ap.add_argument("--role", default="review",
                    help="role to resolve (default: review)")
    ap.add_argument("--no-swap", action="store_true",
                    help="fail instead of swapping the served model")
    ap.add_argument("--show-role", action="store_true",
                    help="print the resolved role and exit")
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--passes", type=int, default=None,
                    help="sweeps to union; one sweep is a noisy sample "
                         "(default: the role's `passes`, else 2)")
    ap.add_argument("--raw", action="store_true",
                    help="print the reply verbatim instead of just findings")
    args = ap.parse_args()

    try:
        role = llmw_roles.resolve(args.role)
    except llmw_roles.RoleError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.show_role:
        print(json.dumps({"role": args.role, "model": role.model,
                          "think": role.think, "launch": role.launch,
                          "source": role.source}, indent=2))
        return 0

    diff = None
    if args.diff == "-":
        diff = sys.stdin.read().strip()
    elif args.diff:
        diff = Path(args.diff).read_text("utf-8")
    if not args.file and not diff:
        print("error: nothing to review — pass -f FILE or --diff", file=sys.stderr)
        return 2
    for path in args.file:
        if not path.is_file():
            print(f"error: missing file {path}", file=sys.stderr)
            return 2

    try:
        llmw_roles.ensure_served(role, allow_swap=not args.no_swap)
        base, key = llmw_roles.endpoint()
    except llmw_roles.RoleError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    body = {
        "model": role.model,
        "messages": [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": build_prompt(args.file, diff, args.focus)}],
        "temperature": role.temperature,
        "max_tokens": args.max_tokens or role.max_tokens,
        **role.request_extras(),
    }

    collected: list[list[str]] = []
    started = time.time()
    last_answer = ""
    sweeps = args.passes if args.passes is not None else max(role.passes, 2)
    for attempt in range(max(1, sweeps)):
        try:
            resp = post(base, key, body, args.timeout)
        except urllib.error.HTTPError as exc:
            print(f"http {exc.code}: {exc.read().decode()[:400]}", file=sys.stderr)
            return 1
        except urllib.error.URLError as exc:
            print(f"transport: {exc}", file=sys.stderr)
            return 1

        message = resp["choices"][0]["message"]
        answer = (message.get("content") or "").strip()
        thinking = message.get("reasoning") or message.get("reasoning_content") or ""
        if answer:
            last_answer = answer
            collected.append(findings(answer))
        elif thinking:
            print(f"# pass {attempt + 1}: spent {len(thinking)} chars thinking, "
                  f"answered nothing — skipped", file=sys.stderr)
        log = Path("/tmp") / f"llmw_review-{int(started)}-{attempt + 1}.json"
        log.write_text(json.dumps({"request": body, "response": resp}, indent=2))
    elapsed = time.time() - started
    answer = last_answer

    if not collected:
        print(f"error: no pass produced an answer — raise --max-tokens or set "
              f"`think = false` for role '{args.role}'", file=sys.stderr)
        return 2

    merged = merge(collected)
    print(f"# {role.model} | {len(merged)} findings over {len(collected)} "
          f"pass(es) | {elapsed:.0f}s", file=sys.stderr)
    if args.raw:
        print(answer)
        return 0
    if not merged:
        print(answer)
        return 0
    width = len(collected)
    for _line, text, count in merged:
        mark = "" if width == 1 else f"[{count}/{width}] "
        print(f"{mark}{text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
