#!/usr/bin/env python3
"""Capture live daemon payloads as TUI test fixtures.

Run against a healthy `llmw daemon`; writes one JSON file per endpoint into
tests/fixtures/. Secrets are scrubbed before anything touches disk: catalog
entries carry `last_launch_args`, which contains the vLLM `--api-key` value.

    python tools/capture_tui_fixtures.py [--repo REPO]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from llmw.client import AdminClient

FIXTURE_DIR = Path(__file__).resolve().parent.parent / "tests" / "fixtures"
SECRET_FLAGS = ("--api-key", "--hf-token")
SCRUBBED = "***scrubbed***"


def scrub_args(args: list[str]) -> list[str]:
    """Replace the value following any secret-bearing flag."""
    out = list(args)
    for i, item in enumerate(out[:-1]):
        if item in SECRET_FLAGS:
            out[i + 1] = SCRUBBED
    return out


def scrub_payload(payload: Any) -> Any:
    """Walk a decoded payload and scrub every launch-args list found."""
    if isinstance(payload, dict):
        return {
            k: scrub_args(v) if k in ("last_launch_args", "args") and isinstance(v, list) else scrub_payload(v)
            for k, v in payload.items()
        }
    if isinstance(payload, list):
        return [scrub_payload(v) for v in payload]
    return payload


def write_fixture(name: str, payload: Any) -> Path:
    path = FIXTURE_DIR / f"{name}.json"
    path.write_text(json.dumps(scrub_payload(payload), indent=2) + "\n", encoding="utf-8")
    return path


def capture(client: AdminClient, repo: str | None) -> list[Path]:
    written = [
        write_fixture("hw", client.hw()),
        write_fixture("gpu", client.gpu()),
        write_fixture("status", client.status()),
        write_fixture("catalog", client.list_catalog()),
    ]
    if repo:
        written.append(write_fixture("plan", client.plan(repo)))
    return written


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", help="repo to capture a /plan response for")
    args = ap.parse_args()

    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    client = AdminClient()
    if not client.is_up():
        print("daemon not reachable — start it with `llmw daemon --detach`")
        return 1
    for path in capture(client, args.repo):
        print(f"wrote {path.relative_to(path.parent.parent.parent)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
