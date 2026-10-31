"""llmw TUI — keyboard-driven local LM manager.

Layering: models (pure data) ← glue (pure conversion) ← workers (all HTTP and
threading) ← screens (widgets). Nothing below workers imports Textual, and
nothing above models touches wire dicts.
"""
from __future__ import annotations

__all__ = ["run_tui"]


def run_tui(*args, **kwargs):
    """Late import: `import llmw.tui` must not require Textual to be installed."""
    from llmw.tui.app import run_tui as _run

    return _run(*args, **kwargs)
