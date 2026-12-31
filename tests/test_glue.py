from llmw.tui.glue import (
    baseline,
    deploy_plan,
    deployability,
    gpu_card,
    gpu_snapshot,
    gpu_statics,
    model_row,
    model_rows,
    released,
    serving_state,
)
from llmw.tui.models import (
    Baseline,
    GpuCard,
    GpuProc,
    GpuSnapshot,
    GpuStatic,
    ModelRow,
    ServingState,
)


def test_gpu_snapshot_parses_cards_and_procs(wire):
    payload = wire("gpu")
    snap = gpu_snapshot(payload)
    assert len(snap.gpus) == 4
    first = snap.gpus[0]
    assert isinstance(first.procs[0], GpuProc)
    assert isinstance(snap.ts, float)


def test_gpu_card_all_optional_none():
    d = {
        "index": 0,
        "name": "GPU",
        "gpu_util_pct": None,
        "vram_used_gb": None,
        "vram_total_gb": None,
        "temp_c": None,
        "power_w": None,
        "power_limit_w": None,
        "fan_pct": None,
        "procs": [],
    }
    card = gpu_card(d)
    assert card.gpu_util_pct is None
    assert card.vram_used_gb is None
    assert card.vram_total_gb is None
    assert card.temp_c is None
    assert card.power_w is None
    assert card.power_limit_w is None
    assert card.fan_pct is None
    assert card.vram_used_mb is None


def test_gpu_card_with_error_and_no_procs():
    d = {
        "index": 1,
        "name": "GPU",
        "error": "boom",
        "procs": [],
    }
    card = gpu_card(d)
    assert card.error == "boom"
    assert card.procs == ()


def test_gpu_statics_on_hw_fixture(wire):
    payload = wire("hw")
    statics = gpu_statics(payload)
    assert isinstance(statics, tuple)
    assert all(isinstance(g, GpuStatic) for g in statics)
    assert all(isinstance(g.nvlink_peers, tuple) for g in statics)
    assert all(isinstance(p, int) for g in statics for p in g.nvlink_peers)


def test_serving_state_log_key_maps_to_log_path(wire):
    payload = wire("status")
    state = serving_state(payload)
    assert isinstance(state, ServingState)
    assert state.log_path == payload.get("log")
    assert state.engine is not None


def test_serving_state_running_false_defaults():
    state = serving_state({"running": False})
    assert state.running is False
    assert state.healthy is None
    assert state.engine is None
    assert state.repo is None
    assert state.pid is None
    assert state.port is None
    assert state.uptime_s is None
    assert state.log_path is None


def test_model_rows_on_catalog_fixture(wire):
    payload = wire("catalog")
    rows = model_rows(payload)
    assert isinstance(rows, tuple)
    assert all(isinstance(r, ModelRow) for r in rows)
    assert len(rows) == len(payload["models"])


def test_deployability_flags_and_reasons():
    assert deployability("repo", True) == (True, None)
    assert deployability("repo", False) == (False, "not downloaded — run `llmw pull repo`")
    assert deployability("repo", None) == (True, "downloaded state unknown — daemon predates this build")


def test_model_row_without_downloaded_key():
    d = {"repo": "org/model"}
    row = model_row(d)
    assert row.downloaded is None
    assert row.deployable is True
    assert "daemon" in row.blocked_reason


def test_deploy_plan_threads_repo_and_types(wire):
    payload = wire("plan")
    plan = deploy_plan("org/model", payload)
    assert plan.repo == "org/model"
    assert isinstance(plan.args, tuple)
    assert isinstance(plan.env, dict)
    assert all(isinstance(k, str) and isinstance(v, str) for k, v in plan.env.items())


def test_baseline_subtracts_only_matching_pid():
    card0 = GpuCard(
        index=0, name="g0", gpu_util_pct=None, vram_used_gb=1.0,
        vram_total_gb=10.0, temp_c=None, power_w=None, power_limit_w=None,
        fan_pct=None,
        procs=(GpuProc(pid=100, vram_mb=500.0), GpuProc(pid=200, vram_mb=100.0)),
    )
    card1 = GpuCard(
        index=1, name="g1", gpu_util_pct=None, vram_used_gb=2.0,
        vram_total_gb=10.0, temp_c=None, power_w=None, power_limit_w=None,
        fan_pct=None,
        procs=(GpuProc(pid=100, vram_mb=300.0),),
    )
    snap = GpuSnapshot(gpus=(card0, card1), ts=0.0)
    base = baseline(snap, serve_pid=100)
    assert base.vram_mb == (1024.0 - 500.0, 2048.0 - 300.0)


def test_baseline_with_none_pid_subtracts_nothing():
    card = GpuCard(
        index=0, name="g0", gpu_util_pct=None, vram_used_gb=1.0,
        vram_total_gb=10.0, temp_c=None, power_w=None, power_limit_w=None,
        fan_pct=None,
        procs=(GpuProc(pid=100, vram_mb=500.0),),
    )
    snap = GpuSnapshot(gpus=(card,), ts=0.0)
    base = baseline(snap, serve_pid=None)
    assert base.vram_mb == (1024.0,)


def test_released_true_at_exact_tolerance():
    # 768 MB baseline + 256 MB tolerance == 1.0 GB used: the boundary itself,
    # which the `<=` comparison must accept.
    base = Baseline(vram_mb=(768.0,))
    card = GpuCard(
        index=0, name="g0", gpu_util_pct=None, vram_used_gb=1.0,
        vram_total_gb=10.0, temp_c=None, power_w=None, power_limit_w=None,
        fan_pct=None,
    )
    snap = GpuSnapshot(gpus=(card,), ts=0.0)
    assert released(snap, base, tolerance_mb=256.0) is True


def test_released_false_above_tolerance():
    # One MB past the boundary must fail.
    base = Baseline(vram_mb=(767.0,))
    card = GpuCard(
        index=0, name="g0", gpu_util_pct=None, vram_used_gb=1.0,
        vram_total_gb=10.0, temp_c=None, power_w=None, power_limit_w=None,
        fan_pct=None,
    )
    snap = GpuSnapshot(gpus=(card,), ts=0.0)
    assert released(snap, base, tolerance_mb=256.0) is False


def test_released_ignores_a_drop_below_baseline():
    # NVML's per-process figure excludes the CUDA context, so a correct release
    # lands measurably *below* baseline. The check is one-sided, not a band.
    base = Baseline(vram_mb=(1024.0,))
    card = GpuCard(
        index=0, name="g0", gpu_util_pct=None, vram_used_gb=0.4,
        vram_total_gb=10.0, temp_c=None, power_w=None, power_limit_w=None,
        fan_pct=None,
    )
    snap = GpuSnapshot(gpus=(card,), ts=0.0)
    assert released(snap, base) is True


def test_released_false_when_card_count_mismatch():
    base = Baseline(vram_mb=(1000.0,))
    card = GpuCard(
        index=0, name="g0", gpu_util_pct=None, vram_used_gb=1.0,
        vram_total_gb=10.0, temp_c=None, power_w=None, power_limit_w=None,
        fan_pct=None,
    )
    snap = GpuSnapshot(gpus=(card, card), ts=0.0)
    assert released(snap, base) is False
