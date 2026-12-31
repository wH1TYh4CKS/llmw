"""All HTTP, all timeouts, all error classification. Screens never see
`requests`, futures, or a status code.

Every method returns `Ok`/`Err` and never raises across a thread boundary: a
worker body runs on a worker thread, and an exception escaping it would tear
the UI down with a traceback into a terminal still in raw mode.

Deliberate deviation from plan §3: the `@work(thread=True)` decorators live in
`app.py`, not here. `@work` only decorates methods of a Textual `DOMNode`, so
hosting them here would make `llmw.tui.workers` unimportable without Textual —
and plan §9 requires exactly that import for the fake-client tests. What §3
actually protects (screens never touching HTTP) is preserved: `app.py`'s worker
methods are single delegations to this module.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol, TypeVar

import requests

from llmw.client import AdminClient
from llmw.tui import glue
from llmw.tui.logs import Timer, log_call
from llmw.tui.models import (
    DeployPlan,
    Err,
    GpuSnapshot,
    GpuStatic,
    ModelRow,
    Ok,
    Result,
    ServingState,
)

T = TypeVar("T")

# Timeouts (plan §4). Each is a client-side budget and must never equal the
# server's own deadline for the same operation, or a success reads as a failure.
HW_TIMEOUT = 10.0
TELEMETRY_TIMEOUT = 8.0      # cadence is 2 s; a slow call skips frames, never queues
CATALOG_TIMEOUT = 30.0       # /catalog runs a full disk scan
PLAN_TIMEOUT = 60.0          # /plan can rglob a cold 130 GB repo
SERVE_TIMEOUT = 60.0         # wait=false still downloads/stops the incumbent first
STOP_TIMEOUT = 45.0          # must exceed the backend's own 30 s SIGTERM deadline
PROGRESS_TIMEOUT = 8.0

# Error codes. The UI maps these to banners; nothing else inspects messages.
DAEMON_DOWN = "daemon_down"
AUTH = "auth"
TIMEOUT = "timeout"
UNKNOWN_REPO = "unknown_repo"
PLAN_FAILED = "plan_failed"
SERVE_FAILED = "serve_failed"
HTTP_ERROR = "http_error"
BAD_PAYLOAD = "bad_payload"

AUTH_MESSAGE = (
    "daemon rejected our token — it may be running under a different LLMW_DATA "
    "(e.g. a systemd unit vs your shell)"
)


class RunningWorker(Protocol):
    """Just enough of a Textual Worker for the in-flight guard to be testable."""

    @property
    def is_running(self) -> bool: ...


class InFlight:
    """At most one call of a kind in flight, ever.

    Textual's `exclusive=True` is the wrong tool: it *cancels* the prior worker
    and starts a new one, but a thread worker cannot be interrupted — the
    "cancelled" thread runs its HTTP call to completion and only its result is
    dropped. With an 8 s timeout on a 2 s tick that is up to four concurrent
    requests against the daemon whose slowness caused the backlog. Skipping is
    the only shape that cannot pile up.
    """

    def __init__(self) -> None:
        self._handle: RunningWorker | None = None

    @property
    def busy(self) -> bool:
        return self._handle is not None and self._handle.is_running

    def claim(self, handle: RunningWorker) -> RunningWorker:
        self._handle = handle
        return handle

    def release(self) -> None:
        self._handle = None


def _status_code(exc: requests.RequestException) -> int | None:
    response = getattr(exc, "response", None)
    return None if response is None else response.status_code


def classify(exc: Exception, *, not_found: str = HTTP_ERROR, server_error: str = HTTP_ERROR) -> Err:
    """Exception → typed Err. The only place status codes are interpreted."""
    if isinstance(exc, requests.Timeout):
        return Err(TIMEOUT, "daemon did not answer in time")
    if isinstance(exc, requests.ConnectionError):
        return Err(DAEMON_DOWN, "daemon unreachable — retrying")
    if isinstance(exc, requests.RequestException):
        code = _status_code(exc)
        if code == 401:
            return Err(AUTH, AUTH_MESSAGE)
        if code == 404:
            return Err(not_found, str(exc))
        if code is not None and code >= 500:
            return Err(server_error, str(exc))
        return Err(HTTP_ERROR, str(exc))
    return Err(BAD_PAYLOAD, f"{type(exc).__name__}: {exc}")


class Workers:
    """Owns the AdminClient. Constructed with a fake one in tests."""

    def __init__(self, client: AdminClient | None = None) -> None:
        self.client = client or AdminClient()

    # -------- the single call shape --------
    def _call(self, action: str, fn: Callable[[], T], **codes: str) -> Result[T]:
        """Time it, log it, and turn any failure into an Err. Never raises."""
        with Timer() as timer:
            try:
                value = fn()
            except Exception as exc:  # noqa: BLE001 — a worker must not raise into the UI
                err = classify(exc, **codes)
                log_call(action, err.code, timer.ms, err.message, error=True)
                return err
        log_call(action, "OK", timer.ms)
        return Ok(value)

    # -------- launch-time probes --------
    def reachable(self) -> bool:
        """`/health` is unauthenticated: this proves reachability, not access."""
        return self.client.is_up()

    def authorize(self) -> Result[ServingState]:
        """One authed call, so the UI never claims "daemon reachable" on the
        strength of an endpoint that takes no token."""
        return self.status()

    # -------- data --------
    def hardware(self) -> Result[tuple[GpuStatic, ...]]:
        return self._call(
            "workers.hardware",
            lambda: glue.gpu_statics(self.client.hw()),
        )

    def telemetry(self) -> Result[tuple[GpuSnapshot, ServingState]]:
        """`/gpu` + `/status` in one worker: the dashboard renders them together,
        and two workers would double the in-flight requests per tick."""

        def fetch() -> tuple[GpuSnapshot, ServingState]:
            snapshot = glue.gpu_snapshot(self.client.gpu(timeout=TELEMETRY_TIMEOUT))
            state = glue.serving_state(self.client.status(timeout=TELEMETRY_TIMEOUT))
            return snapshot, state

        return self._call("workers.telemetry", fetch)

    def gpu(self) -> Result[GpuSnapshot]:
        """GPU telemetry alone — the QUIT verify polls this without needing
        `/status`, whose own health probe adds a second or two per call."""
        return self._call(
            "workers.gpu",
            lambda: glue.gpu_snapshot(self.client.gpu(timeout=TELEMETRY_TIMEOUT)),
        )

    def status(self) -> Result[ServingState]:
        return self._call(
            "workers.status",
            lambda: glue.serving_state(self.client.status(timeout=TELEMETRY_TIMEOUT)),
        )

    def catalog(self) -> Result[tuple[ModelRow, ...]]:
        """Never on a timer — `/catalog` runs `catalog.refresh_all()`."""
        return self._call(
            "workers.catalog",
            lambda: glue.model_rows(self.client.list_catalog(timeout=CATALOG_TIMEOUT)),
        )

    def plan(self, repo: str) -> Result[DeployPlan]:
        return self._call(
            "workers.plan",
            lambda: glue.deploy_plan(repo, self.client.plan(repo, timeout=PLAN_TIMEOUT)),
            not_found=UNKNOWN_REPO,
            server_error=PLAN_FAILED,
        )

    # -------- actions --------
    def serve(self, repo: str) -> Result[dict[str, Any]]:
        """`wait=false` + poll: waiting blocks up to 600 s, pins a worker slot,
        and yields no progress. The caller seek-tails the log instead."""
        return self._call(
            "workers.serve",
            lambda: self.client.serve(repo, wait=False, http_timeout=SERVE_TIMEOUT),
            server_error=SERVE_FAILED,
        )

    def stop(self) -> Result[dict[str, Any]]:
        return self._call("workers.stop", lambda: self.client.stop(timeout=STOP_TIMEOUT))
