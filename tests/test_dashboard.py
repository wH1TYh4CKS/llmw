from llmw.tui.models import (
    GpuCard,
    GpuProc,
    GpuSnapshot,
    GpuStatic,
    ServingState,
)
from llmw.tui.screens import dashboard


def card(**kw):
    defaults = dict(
        index=0, name="NVIDIA GeForce RTX 4090",
        gpu_util_pct=0, vram_used_gb=None, vram_total_gb=None,
        temp_c=None, power_w=None, power_limit_w=None, fan_pct=None,
        procs=(), error=None,
    )
    defaults.update(kw)
    return GpuCard(**defaults)


def test_card_label_uses_configured_label(monkeypatch):
    monkeypatch.setattr(dashboard, "GPU_LABELS", {0: "Slot A"})
    assert dashboard.card_label(0, "NVIDIA GeForce RTX 4090") == "Slot A"


def test_card_label_falls_back_to_stripped_name(monkeypatch):
    monkeypatch.setattr(dashboard, "GPU_LABELS", {})
    assert dashboard.card_label(0, "NVIDIA GeForce RTX 4090") == "RTX 4090"


def test_card_label_returns_question_mark_for_empty_name(monkeypatch):
    monkeypatch.setattr(dashboard, "GPU_LABELS", {})
    assert dashboard.card_label(0, "") == "?"


def test_pct_text_none_and_zero():
    assert dashboard.pct_text(None) == "n/a"
    assert dashboard.pct_text(0) == "0%"


def test_vram_text_none_cases():
    c = card(vram_used_gb=None, vram_total_gb=24)
    assert dashboard.vram_text(c) == "n/a"
    c = card(vram_used_gb=1.0, vram_total_gb=None)
    assert dashboard.vram_text(c) == "n/a"


def test_vram_text_formats_used_and_total():
    c = card(vram_used_gb=23.43, vram_total_gb=24.0)
    assert dashboard.vram_text(c) == "23.4/24 GB"


def test_temp_and_fan_text_none_and_formatted():
    c = card(temp_c=None, fan_pct=None)
    assert dashboard.temp_text(c) == "n/a"
    assert dashboard.fan_text(c) == "n/a"
    c = card(temp_c=42, fan_pct=30)
    assert dashboard.temp_text(c) == "42°C"
    assert dashboard.fan_text(c) == "fan 30%"


def test_power_text_variants():
    c = card(power_w=None)
    assert dashboard.power_text(c) == "n/a"
    c = card(power_w=24, power_limit_w=None)
    assert dashboard.power_text(c) == "24W"
    c = card(power_w=24, power_limit_w=390)
    assert dashboard.power_text(c) == "24/390W"


def test_nvlink_text_empty_for_none_and_no_peers():
    assert dashboard.nvlink_text(None) == ""
    static = GpuStatic(index=0, name="x", uuid="u", vram_total_gb=24)
    assert dashboard.nvlink_text(static) == ""


def test_nvlink_text_joins_peers():
    static = GpuStatic(index=0, name="x", uuid="u", vram_total_gb=24, nvlink_peers=(1, 2))
    assert dashboard.nvlink_text(static) == "NVL↔1,2"


def test_card_lines_error_card():
    c = card(error="boom")
    lines = dashboard.card_lines(c)
    assert len(lines) == 2
    assert "unreachable" in lines[1]
    assert "boom" in lines[1]


def test_card_lines_healthy_card_with_nvlink():
    c = card(index=3, name="GPU")
    static = GpuStatic(index=3, name="GPU", uuid="u", vram_total_gb=24, nvlink_peers=(1,))
    lines = dashboard.card_lines(c, static)
    assert len(lines) == 3
    assert "#3" in lines[0]
    assert "NVL↔1" in lines[0]


def test_proc_rows_aggregates_across_gpus():
    procs = (GpuProc(pid=42, vram_mb=100),)
    gpus = tuple(
        card(index=i, procs=procs, vram_used_gb=0.1, vram_total_gb=24)
        for i in range(4)
    )
    snap = GpuSnapshot(gpus=gpus, ts=0)
    rows = dashboard.proc_rows(snap)
    assert len(rows) == 1
    assert rows[0][0] == "42"
    assert rows[0][1] == "400 MB"
    assert rows[0][2] == "0,1,2,3"


def test_proc_rows_marks_serve_pid():
    procs = (GpuProc(pid=7, vram_mb=1),)
    snap = GpuSnapshot(gpus=(card(procs=procs),), ts=0)
    rows = dashboard.proc_rows(snap, serve_pid=7)
    assert rows[0][3] == "llmw"
    other = GpuSnapshot(gpus=(card(procs=(GpuProc(pid=8, vram_mb=1),)),), ts=0)
    rows = dashboard.proc_rows(other, serve_pid=7)
    assert rows[0][3] == ""


def test_proc_rows_sorted_by_pid():
    procs = (GpuProc(pid=3, vram_mb=1), GpuProc(pid=1, vram_mb=1))
    snap = GpuSnapshot(gpus=(card(procs=procs),), ts=0)
    rows = dashboard.proc_rows(snap)
    assert [int(r[0]) for r in rows] == [1, 3]


def test_proc_rows_empty_snapshot():
    snap = GpuSnapshot(gpus=(), ts=0)
    assert dashboard.proc_rows(snap) == ()


def test_serving_text_none():
    assert dashboard.serving_text(None) == "serving: unknown"


def test_serving_text_not_running():
    state = ServingState(running=False)
    assert dashboard.serving_text(state) == "serving: nothing active"


def test_serving_text_running_contains_details():
    state = ServingState(
        running=True, healthy=True, engine="vllm",
        repo="org/model", port=8000, uptime_s=0,
    )
    text = dashboard.serving_text(state)
    assert "org/model" in text
    assert "vllm" in text
    assert ":8000" in text
    assert "healthy" in text


def test_serving_text_renders_uptime_minutes():
    state = ServingState(running=True, healthy=True, uptime_s=125)
    text = dashboard.serving_text(state)
    assert "up 2m" in text
