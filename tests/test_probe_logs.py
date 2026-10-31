import dataclasses
import logging

import pytest

from llmw.tui import logs, probe


# --- probe tests ---

def test_no_active_allowed():
    v = probe.autostart_verdict(status={"running": False})
    assert v.allowed is True
    assert "no model holds active.json" in v.reason
    assert v.pid is None


def test_dead_pid_allowed():
    v = probe.autostart_verdict(status={"running": False, "pid": 42})
    assert v.allowed is True
    assert v.pid == 42
    assert "stale" in v.reason


def test_healthy_allowed():
    v = probe.autostart_verdict(status={"running": True, "pid": 7, "healthy": True})
    assert v.allowed is True
    assert v.pid == 7


def test_loading_refused():
    v = probe.autostart_verdict(status={"running": True, "pid": 7, "healthy": False})
    assert v.allowed is False
    assert v.pid == 7
    assert "7" in v.reason
    assert "loading" in v.reason
    assert "recover" in v.reason


def test_unknown_health_refused():
    v = probe.autostart_verdict(status={"running": True, "pid": 7, "healthy": None})
    assert v.allowed is False
    assert v.pid == 7


def test_injected_status_fn():
    v = probe.autostart_verdict(status_fn=lambda: {"running": False})
    assert v.allowed is True


def test_verdict_frozen():
    v = probe.AutostartVerdict(allowed=True, reason="x")
    with pytest.raises(dataclasses.FrozenInstanceError):
        v.allowed = False


# --- logs tests ---

def test_setup_idempotent():
    logger, ring1 = logs.setup()
    logger2, ring2 = logs.setup()
    assert logger is logger2
    assert ring1 is ring2
    ring_handlers = [h for h in logger.handlers if isinstance(h, logs.RingHandler)]
    assert len(ring_handlers) == 1


def test_ring_keeps_last_n():
    handler = logs.RingHandler(size=3)
    for i in range(5):
        record = logging.LogRecord("test", logging.INFO, __file__, 0, f"line {i}", None, None)
        handler.emit(record)
    assert len(handler.lines) == 3
    assert "line 2" in handler.lines
    assert "line 0" not in handler.lines


def test_ring_tail():
    handler = logs.RingHandler(size=3)
    for i in range(3):
        record = logging.LogRecord("test", logging.INFO, __file__, 0, f"line {i}", None, None)
        handler.emit(record)
    assert handler.tail(0) == ()
    assert handler.tail(2) == ("line 1", "line 2")


def test_format_call():
    assert logs.format_call("action", "OK", 48) == "action OK 48ms"
    assert logs.format_call("action", "OK", 48, "detail") == "action OK 48ms detail"
    assert logs.format_call("action", "OK", 48, "") == "action OK 48ms"


def test_timer_measures():
    with logs.Timer() as t:
        pass
    assert t.ms > 0


def test_log_call_error_level():
    logger = logging.getLogger(logs.LOGGER_NAME)
    records = []

    class Capture(logging.Handler):
        def emit(self, record):
            records.append(record)

    handler = Capture()
    logger.addHandler(handler)
    try:
        logs.log_call("action", "ERR", 1, error=True)
        assert len(records) == 1
        assert records[0].levelno == logging.ERROR
    finally:
        logger.removeHandler(handler)
