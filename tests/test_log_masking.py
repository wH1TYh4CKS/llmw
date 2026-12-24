"""The key leaves llmw at no exit: not through `logs`, `logs -f`, /logs/tail, the deploy screen or a file mode."""
from __future__ import annotations

import stat

import pytest

from llmw import cli, daemon, tokens
from llmw.tui.screens import deploy
from tests._stack import KEY, Stack


@pytest.fixture
def stack(monkeypatch, tmp_path):
    s = Stack(monkeypatch, tmp_path)
    yield s
    s.stop()


def _serve_and_log(stack, text: str):
    assert stack.serve(stack.vllm_model()).status_code == 200
    log = stack.logs.glob("vllm-*.log").__next__()
    log.write_text(text)
    return log


def test_mask_text(stack):
    assert tokens.mask_text(f"a {KEY} b {KEY}") == "a *** b ***"
    assert tokens.mask_text("nothing here") == "nothing here"


def test_logs_command_hides_the_key(stack, capsys):
    _serve_and_log(stack, f"line one\nkey={KEY}\n")
    assert cli.main(["logs"]) == 0
    out = capsys.readouterr().out
    assert KEY not in out and "key=***" in out


def test_logs_follow_hides_the_key_also_when_it_arrives_in_two_halves(stack, tmp_path, capsys, monkeypatch):
    log = _serve_and_log(stack, "start\n")
    half = len(KEY) // 2
    steps = iter([
        lambda: log.open("a").write(f"first {KEY} and {KEY[:half]}"),
        lambda: log.open("a").write(f"{KEY[half:]} end\n"),
    ])

    def sleep(_seconds):
        try:
            next(steps)()
        except StopIteration:
            raise KeyboardInterrupt

    real = tokens.follow_masked
    monkeypatch.setattr(tokens, "follow_masked", lambda path: real(path, sleep=sleep))
    assert cli.main(["logs", "-f"]) == 0
    out = capsys.readouterr().out
    assert KEY not in out and KEY[:half] not in out
    assert out == "start\nfirst *** and *** end\n"


def test_follow_masked_skips_a_cut_first_line(tmp_path, stack):
    path = tmp_path / "big.log"
    path.write_text("x" * 100 + f"{KEY}\nlast\n")
    seen = []

    def sleep(_s):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        for part in tokens.follow_masked(path, tail_bytes=len(KEY) - 3 + 6, sleep=sleep):
            seen.append(part)
    assert "".join(seen) == "last\n"


def test_logs_tail_hides_the_key(stack):
    _serve_and_log(stack, f"one\ntwo {KEY}\n")
    body = stack.get("/logs/tail", which="engine", lines=10).json()
    assert body["lines"] == ["one", "two ***"]


def test_deploy_screen_text_uses_the_shared_mask():
    import inspect
    assert "mask_text" in inspect.getsource(deploy)


def test_both_log_files_are_private(stack, monkeypatch):
    log = _serve_and_log(stack, "x")
    assert stat.S_IMODE(log.stat().st_mode) == 0o600

    class Proc:
        pid = 4242

    class Down:
        def is_up(self):
            return True

    monkeypatch.setattr(cli, "LOG_DIR", stack.logs)
    monkeypatch.setattr(cli, "PID_FILE", stack.run / "daemon.pid")
    monkeypatch.setattr(cli, "RUN_DIR", stack.run)
    monkeypatch.setattr(cli.subprocess, "Popen", lambda *a, **k: Proc())
    monkeypatch.setattr(cli, "AdminClient", Down)
    monkeypatch.setattr(cli.time, "sleep", lambda s: None)
    assert cli._daemon_detach() == 0
    daemon_log = next(stack.logs.glob("daemon-*.log"))
    assert stat.S_IMODE(daemon_log.stat().st_mode) == 0o600


def test_a_missing_log_folder_fails_as_before(tmp_path):
    with pytest.raises(FileNotFoundError):
        tokens.open_private(tmp_path / "nope" / "x.log")


OLD = "sk-llmw-old-made-up-key-9876543210"


def test_every_llmw_key_is_masked_also_one_from_before_a_rotate(stack):
    assert tokens.mask_text(f"a {OLD} b {KEY} c {OLD[:18]}") == "a *** b *** c ***"
    _serve_and_log(stack, f"one\ntwo {OLD}\n")
    assert stack.get("/logs/tail", which="engine", lines=10).json()["lines"] == ["one", "two ***"]


def test_follow_masked_hides_an_old_key_that_arrives_in_pieces(stack, tmp_path):
    path = tmp_path / "f.log"
    path.write_text("a sk-ll")
    pieces = iter(["mw-old-made", "-up-key-9876543210", " end\n"])

    def sleep(_s):
        try:
            text = next(pieces)
        except StopIteration:
            raise KeyboardInterrupt
        with path.open("a") as f:
            f.write(text)

    seen = []
    with pytest.raises(KeyboardInterrupt):
        for part in tokens.follow_masked(path, sleep=sleep):
            seen.append(part)
    assert "".join(seen) == "a *** end\n"


@pytest.mark.asyncio
async def test_deploy_screen_never_shows_a_key_that_arrives_in_two_writes(tmp_path, stack):
    """A key of the user's own shape would not be caught by the pattern, so the stored one is such a key."""
    from textual.widgets import Static
    from llmw.tui.models import DeployPlan, Ok, ServingState
    from llmw.tui.screens.deploy import DeployWizard
    from tests.test_screens_flow import Host, settle

    own = "own-made-up-key-0123456789"
    tokens.API_TOKEN_PATH.write_text(own + "\n")
    log = stack.logs / "vllm-1.log"
    log.write_text(f"loading\nhalf {own[:18]}")
    running = [True]
    wizard = DeployWizard(
        repo="org/model",
        plan_fn=lambda repo: Ok(DeployPlan(repo=repo, engine="vllm")),
        serve_fn=lambda repo: Ok({"pid": 1}),
        status_fn=lambda: Ok(ServingState(running=running[0], healthy=False, log_path=str(log))),
    )
    app = Host(wizard)
    async with app.run_test() as pilot:
        await settle(pilot)
        screen = app.screen
        screen.confirm()
        await settle(pilot, times=10)

        def shown() -> str:
            return str(screen.query_one("#deploy-log", Static).content)

        assert shown() == "loading"
        with log.open("a") as f:
            f.write(f"{own[18:]} done\nbye without line end")
        screen.poll()
        await settle(pilot, times=10)
        assert shown() == "loading\nhalf *** done"
        running[0] = False
        screen.poll()
        await settle(pilot, times=10)
        assert shown() == "loading\nhalf *** done\nbye without line end"
