"""Ring buffer + rotating file for TUI logging. Nobody else formats a log line.

Every worker reports start/result/error with timing here. The ring feeds the
on-screen footer; the file survives the session. Both are fed by one stdlib
logger so a caller cannot write to one and forget the other.
"""
from __future__ import annotations

import logging
import time
from collections import deque
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Deque, Iterable

from llmw.config import LOG_DIR, ensure_dirs

LOGGER_NAME = "llmw.tui"
RING_SIZE = 120
FILE_BYTES = 1_000_000
FILE_BACKUPS = 2
FORMAT = "[%(asctime)s] %(message)s"
DATEFMT = "%H:%M:%S"


class RingHandler(logging.Handler):
    """Keeps the last RING_SIZE formatted lines in memory for the footer."""

    def __init__(self, size: int = RING_SIZE) -> None:
        super().__init__()
        self.lines: Deque[str] = deque(maxlen=size)

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.lines.append(self.format(record))
        except Exception:  # a broken log line must never reach the UI
            pass

    def tail(self, n: int) -> tuple[str, ...]:
        if n <= 0:
            return ()
        return tuple(self.lines)[-n:]


def _file_handler() -> logging.Handler | None:
    """Rotating file under config.LOG_DIR. None when the path is unwritable —
    losing the file is survivable; crashing the TUI over it is not."""
    try:
        ensure_dirs()
        return RotatingFileHandler(
            Path(LOG_DIR) / "tui.log", maxBytes=FILE_BYTES,
            backupCount=FILE_BACKUPS, encoding="utf-8",
        )
    except OSError:
        return None


def setup(level: int = logging.INFO) -> tuple[logging.Logger, RingHandler]:
    """Idempotent: repeated calls reuse the handlers already attached."""
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(level)
    logger.propagate = False

    existing = next((h for h in logger.handlers if isinstance(h, RingHandler)), None)
    if existing is not None:
        return logger, existing

    fmt = logging.Formatter(FORMAT, datefmt=DATEFMT)
    ring = RingHandler()
    ring.setFormatter(fmt)
    logger.addHandler(ring)
    fh = _file_handler()
    if fh is not None:
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger, ring


def get_logger() -> logging.Logger:
    return logging.getLogger(LOGGER_NAME)


def format_call(action: str, result: str, duration_ms: float, detail: str = "") -> str:
    """`workers.poll_gpu OK 48ms` — one shape for every worker report."""
    line = f"{action} {result} {duration_ms:.0f}ms"
    return f"{line} {detail}".rstrip()


def log_call(action: str, result: str, duration_ms: float, detail: str = "", *, error: bool = False) -> None:
    logger = get_logger()
    message = format_call(action, result, duration_ms, detail)
    logger.error(message) if error else logger.info(message)


class Timer:
    """Elapsed-milliseconds context manager, so no worker hand-rolls timing."""

    def __init__(self) -> None:
        self.started = 0.0
        self.ms = 0.0

    def __enter__(self) -> "Timer":
        self.started = time.perf_counter()
        return self

    def __exit__(self, *exc: object) -> None:
        self.ms = (time.perf_counter() - self.started) * 1000


def ring_lines(handler: RingHandler, n: int = 6) -> Iterable[str]:
    return handler.tail(n)
