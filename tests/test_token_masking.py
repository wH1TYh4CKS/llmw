"""The API key never leaves llmw in a file, an answer, a log line or a screen.

The server itself is started with the key (the stand-in proves it received it);
everything llmw writes or says about that start is masked.
"""
from __future__ import annotations

import json

import pytest

from llmw import catalog, cli
from llmw.autoconfig import LaunchPlan
from llmw.backends.base import ActiveState
from llmw.catalog import ModelEntry
from tests._stack import KEY, Stack


@pytest.fixture
def stack(monkeypatch, tmp_path):
    s = Stack(monkeypatch, tmp_path)
    yield s
    s.stop()


def test_active_state_to_dict_masks_args():
    state = ActiveState("o/m", 1, 2, "/l", 0.0, ["--api-key", KEY, "--port", "1"])
    assert KEY not in json.dumps(state.to_dict())
    assert state.args == ["--api-key", KEY, "--port", "1"]


def test_launch_plan_to_dict_masks_args_and_env():
    plan = LaunchPlan(args=["--api_key", KEY], env={"VLLM_API_KEY": KEY, "A": "b"})
    out = json.dumps(plan.to_dict())
    assert KEY not in out and '"A": "b"' in out
    assert plan.args == ["--api_key", KEY] and plan.env["VLLM_API_KEY"] == KEY


def test_model_entry_to_dict_masks_last_launch_args():
    entry = ModelEntry(repo="o/m", last_launch_args=["--api-key", KEY])
    assert KEY not in json.dumps(entry.to_dict())


def test_old_catalog_with_a_key_is_clean_after_the_next_save(stack):
    stack.vllm_model()
    raw = json.loads(stack.catalog_file.read_text())
    raw["org/vmodel"]["last_launch_args"] = ["--api-key", KEY]
    stack.catalog_file.write_text(json.dumps(raw))
    catalog.touch_last_used("org/vmodel")
    assert KEY not in stack.catalog_file.read_text()


@pytest.mark.parametrize("make", ["vllm_model", "llama_model"])
def test_a_start_leaves_no_key_in_files_or_answers(stack, make):
    repo = getattr(stack, make)()
    answers = {"plan": stack.get("/plan", repo=repo, overrides=json.dumps({"host": "127.0.0.1"}))}
    answers["serve"] = stack.serve(repo)
    assert answers["serve"].status_code == 200, answers["serve"].text
    got = stack.standin_got()
    assert KEY in json.dumps(got), "the stand-in server must receive the key"
    (stack.logs / "daemon-1.log").write_text(f"a\nargs: api_key='{KEY}'\nb\n")
    engine = answers["serve"].json()["state"]["engine"]
    (stack.logs / f"{engine}-9999999999.log").write_text(f"x\n--api-key {KEY}\ny\n")
    answers["status"] = stack.get("/status")
    answers["catalog"] = stack.get("/catalog")
    answers["one"] = stack.get(f"/catalog/{repo}")
    answers["tail-daemon"] = stack.get("/logs/tail", which="daemon")
    answers["tail-engine"] = stack.get("/logs/tail", which="engine")
    for name, resp in answers.items():
        assert resp.status_code == 200, (name, resp.text)
        assert KEY not in resp.text, name
    assert "a" in answers["tail-daemon"].json()["lines"]
    for name, text in stack.files().items():
        assert KEY not in text, name


def test_the_command_line_tool_prints_no_key(stack, capsys):
    repo = stack.vllm_model()
    assert cli.main(["use", repo, "--no-wait"]) == 0
    printed = capsys.readouterr()
    assert KEY not in printed.out + printed.err
    assert KEY in json.dumps(stack.standin_got())
    assert cli.main(["use", repo, "--dry-run"]) == 0
    dry = capsys.readouterr()
    assert KEY not in dry.out + dry.err
    for name, text in stack.files().items():
        assert KEY not in text, name


@pytest.mark.asyncio
async def test_deploy_screen_log_window_hides_the_key(stack):
    from textual.widgets import Static

    from llmw.tui.models import DeployPlan, Ok, ServingState
    from llmw.tui.screens.deploy import DeployWizard
    from tests.test_screens_flow import Host, settle

    log = stack.logs / "vllm-1.log"
    log.write_text(f"loading\nnon-default args: api_key=['{KEY}']\n")
    wizard = DeployWizard(
        repo="org/model",
        plan_fn=lambda repo: Ok(DeployPlan(repo=repo, engine="vllm")),
        serve_fn=lambda repo: Ok({"pid": 1}),
        status_fn=lambda: Ok(ServingState(running=True, healthy=False, log_path=str(log))),
    )
    app = Host(wizard)
    async with app.run_test() as pilot:
        await settle(pilot)
        app.screen.confirm()
        await settle(pilot, times=10)
        shown = str(app.screen.query_one("#deploy-log", Static).content)
        assert "loading" in shown
        assert KEY not in shown
