import time
from pathlib import Path

from llmw.tui.screens import quit as quit_screen
from llmw.tui.screens import report
from llmw.tui.models import GpuCard, GpuProc, GpuSnapshot, GpuStatic, ServingState


def card(**kw):
    defaults = dict(
        index=0,
        name="test",
        gpu_util_pct=50,
        vram_used_gb=10.0,
        vram_total_gb=24.0,
        temp_c=60,
        power_w=100.0,
        power_limit_w=250.0,
        fan_pct=30,
        procs=(),
        error=None,
    )
    defaults.update(kw)
    return GpuCard(**defaults)


def test_confirm_text_running_model_names_repo_pid_port():
    serving = ServingState(
        running=True,
        repo="org/model",
        pid=1234,
        port=8000,
    )
    text = quit_screen.confirm_text(serving, full=False)
    assert "org/model" in text
    assert "1234" in text
    assert ":8000" in text


def test_confirm_text_none_serving_says_nothing():
    text = quit_screen.confirm_text(None, full=False)
    assert "nothing is serving" in text


def test_confirm_text_not_running_says_nothing():
    serving = ServingState(running=False)
    text = quit_screen.confirm_text(serving, full=False)
    assert "nothing is serving" in text


def test_confirm_text_full_mentions_daemon_and_lan():
    serving = ServingState(running=True, repo="m", pid=1, port=2)
    text = quit_screen.confirm_text(serving, full=True)
    assert "daemon" in text
    assert "LAN" in text


def test_confirm_text_not_full_says_daemon_keeps_running():
    serving = ServingState(running=True, repo="m", pid=1, port=2)
    text = quit_screen.confirm_text(serving, full=False)
    assert "keeps running" in text


def test_verify_text_released_singular():
    text = quit_screen.verify_text(True, 1)
    assert "released" in text
    assert "check" in text
    assert "checks" not in text


def test_verify_text_released_plural():
    text = quit_screen.verify_text(True, 3)
    assert "released" in text
    assert "checks" in text


def test_verify_text_not_released_names_count():
    text = quit_screen.verify_text(False, 5)
    assert "still held" in text
    assert "5" in text


def test_report_text_none_snapshot_has_header_and_message():
    text = report.report_text(None, (), None)
    assert "llmw report" in text
    assert "no GPU snapshot" in text


def test_report_text_includes_per_gpu_telemetry():
    gpu = card(index=0, name="A", gpu_util_pct=42, vram_used_gb=8.0,
               vram_total_gb=16.0, temp_c=55, power_w=120.0, power_limit_w=200.0)
    snapshot = GpuSnapshot(gpus=(gpu,), ts=time.time())
    text = report.report_text(snapshot, (), None)
    assert "util=42%" in text
    assert "vram=8.0/16.0GB" in text
    assert "temp=55C" in text
    assert "power=120.0/200.0W" in text


def test_report_text_unreachable_card():
    gpu = card(index=0, error="nvml error")
    snapshot = GpuSnapshot(gpus=(gpu,), ts=time.time())
    text = report.report_text(snapshot, (), None)
    assert "unreachable" in text
    assert "nvml error" in text
    assert "util=" not in text


def test_report_text_nvlink_peers_and_dash():
    gpu0 = card(index=0)
    gpu1 = card(index=1)
    snapshot = GpuSnapshot(gpus=(gpu0, gpu1), ts=time.time())
    statics = (GpuStatic(index=0, name="x", uuid="u", vram_total_gb=24.0, nvlink_peers=(1,)),)
    text = report.report_text(snapshot, statics, None)
    assert "nvlink=1" in text
    assert "nvlink=-" in text


def test_report_text_no_processes_lists_none():
    gpu = card(index=0, procs=())
    snapshot = GpuSnapshot(gpus=(gpu,), ts=time.time())
    text = report.report_text(snapshot, (), None)
    assert "(none)" in text


def test_report_text_lists_process_row():
    proc = GpuProc(pid=999, vram_mb=1234.5)
    gpu = card(index=0, procs=(proc,))
    snapshot = GpuSnapshot(gpus=(gpu,), ts=time.time())
    text = report.report_text(snapshot, (), None)
    assert "pid=999" in text


def test_report_text_ends_with_newline():
    gpu = card(index=0)
    snapshot = GpuSnapshot(gpus=(gpu,), ts=time.time())
    text = report.report_text(snapshot, (), None)
    assert text.endswith("\n")


def test_save_report_writes_inside_report_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "DATA_DIR", tmp_path)
    text = "hello\n"
    path = report.save_report(text)
    assert path.parent == report.report_dir()
    assert path.name.startswith("report-")
    assert path.name.endswith(".txt")
    assert path.read_text() == text


def test_save_report_round_trips_exact_text(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "DATA_DIR", tmp_path)
    text = "line1\nline2\n"
    path = report.save_report(text)
    assert path.read_text() == text
