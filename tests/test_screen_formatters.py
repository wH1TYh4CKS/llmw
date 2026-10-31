import pytest

from llmw.tui.screens import model_list, deploy
from llmw.tui.models import ModelRow, DeployPlan, ServingState


def row(**kw):
    defaults = dict(
        repo="repo",
        quantization=None,
        dtype=None,
        size_gb=None,
        context_length=None,
        is_moe=False,
        downloaded=None,
        deployable=True,
        blocked_reason=None,
    )
    defaults.update(kw)
    return ModelRow(**defaults)


def plan(**kw):
    defaults = dict(
        repo="repo",
        engine=None,
        args=(),
        env={},
        explanation=(),
        warnings=(),
    )
    defaults.update(kw)
    return DeployPlan(**defaults)


# ---------- model_list ----------

def test_size_text_none():
    assert model_list.size_text(row()) == "?"


def test_size_text_value():
    assert model_list.size_text(row(size_gb=51.8)) == "51.8 GB"


def test_ctx_text_none():
    assert model_list.ctx_text(row()) == "?"


def test_ctx_text_thousands():
    assert model_list.ctx_text(row(context_length=32768)) == "32,768"


def test_quant_text_falls_back_to_dtype():
    assert model_list.quant_text(row(dtype="q4")) == "q4"


def test_quant_text_moe_suffix():
    assert model_list.quant_text(row(quantization="q4", is_moe=True)) == "q4 moe"


def test_badge_downloaded():
    assert model_list.badge(row(downloaded=True)) == model_list.BADGE_ACTIVE


def test_badge_not_downloaded():
    assert model_list.badge(row(downloaded=False)) == model_list.BADGE_ABSENT


def test_badge_unknown():
    assert model_list.badge(row(downloaded=None)) == model_list.BADGE_UNKNOWN


def test_row_cells_length_and_first():
    cells = model_list.row_cells(row(repo="org/model"))
    assert len(cells) == 5
    assert cells[0] == "org/model"


def test_hint_for_none():
    assert model_list.hint_for(None) == ""


def test_hint_for_blocked():
    assert model_list.hint_for(row(blocked_reason="no room")) == "no room"


def test_hint_for_deployable():
    hint = model_list.hint_for(row(repo="org/model"))
    assert "org/model" in hint
    assert "deploy" in hint


# ---------- deploy ----------

def test_parallel_text_extracts_all():
    p = plan(args=[
        "--tensor-parallel-size", "2",
        "--pipeline-parallel-size", "2",
        "--max-model-len", "4096",
    ])
    text = deploy.parallel_text(p)
    assert "TP=2" in text
    assert "PP=2" in text
    assert "ctx=4096" in text


def test_parallel_text_llama_cpp_ctx():
    p = plan(args=["-c", "32768"])
    assert "ctx=32768" in deploy.parallel_text(p)


def test_parallel_text_defaults():
    assert deploy.parallel_text(plan()) == "engine defaults"


def test_devices_text_with_env():
    p = plan(env={"CUDA_VISIBLE_DEVICES": "0,2,1,3"})
    assert deploy.devices_text(p) == "GPUs 0,2,1,3"


def test_devices_text_default():
    assert "default" in deploy.devices_text(plan())


def test_replace_warning_none():
    assert deploy.replace_warning(None) == ""


def test_replace_warning_not_running():
    assert deploy.replace_warning(ServingState(running=False)) == ""


def test_replace_warning_running():
    state = ServingState(running=True, repo="org/model")
    assert "org/model" in deploy.replace_warning(state)


def test_plan_lines_includes_repo_and_warnings():
    p = plan(repo="org/model", warnings=["w1", "w2"])
    lines = deploy.plan_lines(p, None)
    assert lines[0] == "org/model  (engine auto)"
    assert "! w1" in lines
    assert "! w2" in lines


def test_plan_lines_includes_replace_warning():
    p = plan(repo="new")
    serving = ServingState(running=True, repo="old")
    lines = deploy.plan_lines(p, serving)
    assert any("old" in line for line in lines)


def test_progress_text_none():
    assert "waiting" in deploy.progress_text(None, False)


def test_progress_text_healthy():
    state = ServingState(running=True, healthy=True, repo="org/model", port=8000)
    text = deploy.progress_text(state, True)
    assert "org/model" in text
    assert "8000" in text


def test_progress_text_loading():
    state = ServingState(running=True, healthy=False)
    assert "loading" in deploy.progress_text(state, True)


def test_progress_text_exited():
    state = ServingState(running=False)
    assert "exited" in deploy.progress_text(state, True)


def test_progress_text_starting():
    state = ServingState(running=False)
    assert "starting" in deploy.progress_text(state, False)
