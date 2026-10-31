"""`workers.py` against a fake AdminClient. No socket is opened.

The guard test is the important one: skipping is what keeps a slow daemon from
accumulating four concurrent 8 s requests behind a 2 s tick.
"""
from __future__ import annotations

import requests

from llmw.tui import workers as W
from llmw.tui.models import Err, Ok
from llmw.tui.workers import InFlight, Workers


class FakeClient:
    """Records calls and replays scripted results (values or exceptions)."""

    def __init__(self, **scripted):
        self.scripted = scripted
        self.calls: list[str] = []

    def _play(self, name, default=None):
        self.calls.append(name)
        outcome = self.scripted.get(name, default)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def is_up(self):
        return self._play("is_up", True)

    def hw(self):
        return self._play("hw", {"gpus": []})

    def gpu(self, timeout=None):
        return self._play("gpu", {"gpus": [], "ts": 1.0})

    def status(self, timeout=None):
        return self._play("status", {"running": False})

    def list_catalog(self, timeout=None):
        return self._play("list_catalog", {"models": []})

    def plan(self, repo, overrides=None, timeout=None):
        return self._play("plan", {"args": [], "env": {}})

    def serve(self, repo, overrides=None, wait=True, timeout_s=600.0, http_timeout=None):
        return self._play("serve", {"pid": 1})

    def stop(self, timeout=None):
        return self._play("stop", {"stopped": True})


def http_error(status: int) -> requests.HTTPError:
    response = requests.Response()
    response.status_code = status
    return requests.HTTPError(f"{status} error", response=response)


# -------- happy paths --------
def test_telemetry_returns_snapshot_and_serving_state(wire):
    client = FakeClient(gpu=wire("gpu"), status=wire("status"))
    result = Workers(client).telemetry()
    assert isinstance(result, Ok)
    snapshot, serving = result.value
    assert len(snapshot.gpus) == 4
    assert serving.running is True


def test_telemetry_issues_exactly_one_gpu_and_one_status_call(wire):
    client = FakeClient(gpu=wire("gpu"), status=wire("status"))
    Workers(client).telemetry()
    assert client.calls == ["gpu", "status"]


def test_catalog_converts_rows(wire):
    result = Workers(FakeClient(list_catalog=wire("catalog"))).catalog()
    assert isinstance(result, Ok)
    assert len(result.value) == len(wire("catalog")["models"])


def test_plan_threads_the_requested_repo(wire):
    result = Workers(FakeClient(plan=wire("plan"))).plan("org/model")
    assert isinstance(result, Ok)
    assert result.value.repo == "org/model"


def test_hardware_parses_static_profile(wire):
    result = Workers(FakeClient(hw=wire("hw"))).hardware()
    assert isinstance(result, Ok)
    assert result.value[0].nvlink_peers == (2,)


def test_serve_never_blocks_on_the_server_side_wait():
    calls = {}

    class RecordingClient(FakeClient):
        def serve(self, repo, overrides=None, wait=True, timeout_s=600.0, http_timeout=None):
            calls.update(wait=wait, http_timeout=http_timeout)
            return {"pid": 1}

    Workers(RecordingClient()).serve("org/model")
    assert calls == {"wait": False, "http_timeout": W.SERVE_TIMEOUT}


def test_stop_uses_a_timeout_above_the_backends_own_deadline():
    seen = {}

    class RecordingClient(FakeClient):
        def stop(self, timeout=None):
            seen["timeout"] = timeout
            return {"stopped": True}

    Workers(RecordingClient()).stop()
    assert seen["timeout"] == W.STOP_TIMEOUT
    assert W.STOP_TIMEOUT > 30.0


# -------- error classification --------
def test_connection_error_becomes_daemon_down():
    result = Workers(FakeClient(gpu=requests.ConnectionError("refused"))).telemetry()
    assert isinstance(result, Err)
    assert result.code == W.DAEMON_DOWN


def test_timeout_becomes_timeout_err():
    result = Workers(FakeClient(gpu=requests.Timeout("slow"))).telemetry()
    assert isinstance(result, Err)
    assert result.code == W.TIMEOUT


def test_401_becomes_auth_and_names_the_data_dir_skew():
    result = Workers(FakeClient(status=http_error(401))).status()
    assert isinstance(result, Err)
    assert result.code == W.AUTH
    assert "LLMW_DATA" in result.message


def test_plan_404_is_unknown_repo_not_generic_http_error():
    result = Workers(FakeClient(plan=http_error(404))).plan("org/nope")
    assert isinstance(result, Err)
    assert result.code == W.UNKNOWN_REPO


def test_plan_500_is_plan_failed():
    result = Workers(FakeClient(plan=http_error(500))).plan("org/model")
    assert isinstance(result, Err)
    assert result.code == W.PLAN_FAILED


def test_404_outside_plan_stays_a_plain_http_error():
    result = Workers(FakeClient(status=http_error(404))).status()
    assert isinstance(result, Err)
    assert result.code == W.HTTP_ERROR


def test_a_non_requests_exception_never_escapes_the_worker():
    result = Workers(FakeClient(gpu=KeyError("vram_used_gb"))).telemetry()
    assert isinstance(result, Err)
    assert result.code == W.BAD_PAYLOAD


def test_authorize_uses_an_authed_endpoint_not_health():
    client = FakeClient()
    Workers(client).authorize()
    assert "status" in client.calls
    assert "is_up" not in client.calls


def test_reachable_uses_health_only():
    client = FakeClient()
    assert Workers(client).reachable() is True
    assert client.calls == ["is_up"]


# -------- in-flight guard --------
class FakeWorker:
    def __init__(self, running: bool = True):
        self.is_running = running


def test_guard_is_free_before_any_call():
    assert InFlight().busy is False


def test_guard_reports_busy_while_a_call_runs():
    flight = InFlight()
    flight.claim(FakeWorker(running=True))
    assert flight.busy is True


def test_guard_frees_when_the_handle_stops_running():
    flight = InFlight()
    handle = FakeWorker(running=True)
    flight.claim(handle)
    handle.is_running = False
    assert flight.busy is False


def test_a_tick_during_a_slow_call_issues_no_second_request():
    """The whole point: skipped frames, never queued work."""
    flight = InFlight()
    client = FakeClient()
    workers = Workers(client)

    def tick():
        if flight.busy:
            return
        flight.claim(FakeWorker(running=True))
        workers.telemetry()

    tick()
    first = list(client.calls)
    tick()
    tick()
    assert client.calls == first


def test_release_lets_the_next_tick_through():
    flight = InFlight()
    flight.claim(FakeWorker(running=True))
    flight.release()
    assert flight.busy is False
