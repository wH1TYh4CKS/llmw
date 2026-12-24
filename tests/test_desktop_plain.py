"""A state folder that cannot be written is one plain line, with no traceback.

Every call that would touch the system is replaced.
"""
from __future__ import annotations

import pytest

from llmw import cli
from tests.test_desktop import signals, stack, system  # noqa: F401  (fixtures)
from tests.test_desktop_rework import owe_desktop


def test_serve_pid_as_a_folder_is_no_traceback(capsys, stack, system):
    owe_desktop(system)
    (stack.run / "serve.pid").mkdir()
    stack.active_file.write_text(
        '{"repo": "o/m", "pid": 999999999, "port": 1, "log_path": "l", "started_at": 0, "args": []}')
    assert cli.main(["stop", "--restore"]) == 1
    err = capsys.readouterr().err
    assert system.asked == [] and "Traceback" not in err and f"unknown: {stack.run / 'serve.pid'}" in err
    assert cli.main(["stop"]) == 1
    assert capsys.readouterr().err.count("\n") == 1


@pytest.mark.parametrize("command", [["stop", "--restore"], ["use", "REPO", "--preempt"]], ids=["restore", "use"])
def test_a_preempt_lock_that_cannot_be_opened_is_one_line(capsys, stack, system, command):
    repo = stack.vllm_model()
    owe_desktop(system)
    (stack.run / "preempt.lock").touch(mode=0o400)
    assert cli.main([repo if a == "REPO" else a for a in command]) == 1
    lines = [n for n in capsys.readouterr().err.splitlines() if "preempt.lock" in n]
    assert len(lines) == 1 and system.asked == [] and stack.started == []


@pytest.mark.parametrize("command", [["stop"], ["use", "REPO"]], ids=["stop", "use"])
def test_a_start_lock_that_cannot_be_opened_is_one_line(capsys, stack, system, command):
    system.cards = []
    repo = stack.vllm_model()
    (stack.run / "serve.pid").write_text("starting")
    (stack.run / "start.lock").touch(mode=0o400)
    assert cli.main([repo if a == "REPO" else a for a in command]) == 1
    err = capsys.readouterr().err
    assert err.count("\n") == 1 and "start.lock" in err and stack.started == []
