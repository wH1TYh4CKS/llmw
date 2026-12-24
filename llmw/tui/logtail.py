"""Seek-tail of a serving log. Local file reads only — no daemon, no HTTP.

Not a plan §3 module: §7 assigns seek-tailing to the deploy wizard, but the
mechanics are pure and easy to get wrong (offset reset on path change, tqdm
carriage returns), so they live here where they can be tested without a screen.

Why not `/logs/tail`: that handler does `read_text()` on the whole file, then
`replace("\\r", "\\n")`, then `split`, then a comprehension — three full copies
per call. vLLM logs carry tqdm carriage returns and reach hundreds of MB; at a
3 s cadence that burns daemon CPU and RAM for the entire load. The TUI is
localhost-only and `/status` hands back `log`, so we read the file directly.
"""
from __future__ import annotations

import os
from pathlib import Path

from llmw.tui.models import LogTail

WINDOW_BYTES = 64 * 1024
KEEP_LINES = 40


def split_lines(chunk: str) -> tuple[str, ...]:
    """vLLM's progress bars use carriage returns; each is its own line."""
    return tuple(line for line in chunk.replace("\r", "\n").split("\n") if line.strip())


def read_from(path: str, offset: int, window: int = WINDOW_BYTES,
              final: bool = False) -> tuple[tuple[str, ...], int]:
    """Read from `offset` to the last line end (capped at `window`). Returns (lines, new offset).

    A line still being written stays unread, so a key is never shown in two
    pieces the mask cannot match; `final` (the server has ended) reads it too.
    A file that shrank — rotated, or replaced by a new run — resets to 0 rather
    than seeking past its end.
    """
    try:
        size = os.path.getsize(path)
    except OSError:
        return (), offset
    if size < offset:
        offset = 0
    if size == offset:
        return (), offset
    start = max(offset, size - window)
    cut = start > offset  # the window may begin inside a line
    try:
        with open(path, "rb") as handle:
            handle.seek(start - cut)
            data = handle.read(size - start + cut)
    except OSError:
        return (), offset
    end = len(data) if final else max(data.rfind(b"\n"), data.rfind(b"\r")) + 1
    begin = 0
    if cut:
        ends = [i for i in (data.find(b"\n"), data.find(b"\r")) if i >= 0]
        begin = min(ends) + 1 if ends else len(data)
    if end <= begin:
        return (), offset
    return split_lines(data[begin:end].decode("utf-8", "replace")), start - cut + end


def advance(tail: LogTail | None, path: str | None, keep: int = KEEP_LINES,
            final: bool = False) -> LogTail | None:
    """Next window for `path`, carrying at most `keep` rendered lines.

    The offset belongs to the path, not to the wizard: `log_path` is new per
    launch (`LOG_DIR/<engine>-<ts>.log`), so a changed path resets the offset to
    0. Tailing the old path would replay the *previous* run's log, including its
    stale "healthy" lines.
    """
    if not path:
        return None
    if tail is None or tail.path != path:
        tail = LogTail(path=path, lines=(), offset=0)
    lines, offset = read_from(tail.path, tail.offset, final=final)
    if not lines and offset == tail.offset:
        return tail
    combined = (tail.lines + lines)[-keep:]
    return LogTail(path=tail.path, lines=combined, offset=offset)


def is_readable(path: str | None) -> bool:
    """False when the daemon writes somewhere we cannot see (a different
    `LLMW_LOGS`) — the wizard then falls back to `/logs/tail` and says so."""
    if not path:
        return False
    return os.access(Path(path), os.R_OK)
