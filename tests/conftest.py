"""Shared fixtures. No test here contacts a daemon, a GPU, or a subprocess.

The JSON files under tests/fixtures/ are real daemon responses captured by
tools/capture_tui_fixtures.py (secrets scrubbed at capture time).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures"


def load_fixture(name: str) -> Any:
    return json.loads((FIXTURE_DIR / f"{name}.json").read_text(encoding="utf-8"))


@pytest.fixture
def wire() -> Any:
    """Access captured wire payloads by endpoint name: wire("gpu")."""
    return load_fixture
