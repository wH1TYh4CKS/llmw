"""`builtins.py` — the fence. Everything runs inside a tmp workspace.

These tests are the trust boundary written down: if one of them starts passing
for the wrong reason, the agent has gained a capability nobody granted it.
"""
from __future__ import annotations

import pytest

from llmw.agent.builtins import (
    MAX_OUTPUT_CHARS,
    Workspace,
    blocked_command,
    default_registry,
    truncate,
)
from llmw.agent.tools import ToolCall


@pytest.fixture
def workspace(tmp_path):
    (tmp_path / "notes.txt").write_text("alpha\nbeta\ngamma\n", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "deep.txt").write_text("needle here\n", encoding="utf-8")
    return tmp_path


def call(registry, name, **arguments) -> str:
    return registry.dispatch(ToolCall("c1", name, arguments)).content


def test_truncate_labels_the_cut():
    out = truncate("x" * (MAX_OUTPUT_CHARS + 10))
    assert out.startswith("x" * 50) and "truncated, 10 more chars" in out


def test_short_output_is_untouched():
    assert truncate("hello") == "hello"


def test_resolve_rejects_parent_escape(tmp_path):
    ws = Workspace.at(tmp_path)
    with pytest.raises(ValueError):
        ws.resolve("../etc/passwd")


def test_resolve_rejects_absolute_path(tmp_path):
    ws = Workspace.at(tmp_path)
    with pytest.raises(ValueError):
        ws.resolve("/etc/passwd")


def test_resolve_allows_nested(tmp_path):
    (tmp_path / "a").mkdir()
    assert Workspace.at(tmp_path).resolve("a").name == "a"


@pytest.mark.parametrize("command", ["rm -rf /", "sudo ls", "/bin/rm x", "systemctl stop llmw"])
def test_blocked_commands(command):
    assert blocked_command(command) is not None


@pytest.mark.parametrize("command", ["ls -la", "grep rm notes.txt", "python -c 'print(1)'"])
def test_allowed_commands(command):
    assert blocked_command(command) is None


def test_read_file_reads_inside_and_refuses_outside(workspace):
    reg, _ = default_registry(workspace)
    assert call(reg, "read_file", path="notes.txt") == "alpha\nbeta\ngamma\n"
    assert "escapes workspace" in call(reg, "read_file", path="../secret")


def test_read_file_missing_is_an_error_string(workspace):
    reg, _ = default_registry(workspace)
    assert call(reg, "read_file", path="nope.txt").startswith("error: not a file")


def yes(_command):
    return True


def no(_command):
    return False


def test_default_registry_has_no_bash(workspace):
    reg, _ = default_registry(workspace)
    assert "bash" not in reg.names()
    assert "no tool named 'bash'" in call(reg, "bash", command="ls")


# Commands that pass the program-name check but reach outside the workspace
# or change files. Each one must run nothing unless bash is on AND answered yes.
BYPASSES = [
    "true;rm -v ../outside.txt",
    "ls; rm -v ../outside.txt",
    "env rm -v ../outside.txt",
    "find .. -name outside.txt -delete",
    "echo changed > a.txt",
    "cat ../outside.txt > a.txt",
]


@pytest.fixture
def two_files(workspace):
    root = workspace / "root"
    root.mkdir()
    (workspace / "outside.txt").write_text("keep", encoding="utf-8")
    (root / "a.txt").write_text("original", encoding="utf-8")
    return root


@pytest.mark.parametrize("command", BYPASSES)
def test_bypass_commands_run_nothing_by_default(two_files, command):
    reg, _ = default_registry(two_files)
    call(reg, "bash", command=command)
    assert (two_files.parent / "outside.txt").read_text(encoding="utf-8") == "keep"
    assert (two_files / "a.txt").read_text(encoding="utf-8") == "original"


@pytest.mark.parametrize("command", BYPASSES)
def test_bypass_commands_run_nothing_when_answered_no(two_files, command):
    reg, _ = default_registry(two_files, allow_bash=True, confirm=no)
    assert "declined" in call(reg, "bash", command=command)
    assert (two_files.parent / "outside.txt").read_text(encoding="utf-8") == "keep"
    assert (two_files / "a.txt").read_text(encoding="utf-8") == "original"


def test_allowed_bash_without_a_terminal_declines(workspace, monkeypatch):
    import sys
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False, raising=False)
    reg, _ = default_registry(workspace, allow_bash=True)
    assert "declined" in call(reg, "bash", command="ls")


def test_bash_runs_in_the_workspace(workspace):
    reg, _ = default_registry(workspace, allow_bash=True, confirm=yes)
    assert "notes.txt" in call(reg, "bash", command="ls")


def test_bash_reports_exit_code(workspace):
    reg, _ = default_registry(workspace, allow_bash=True, confirm=yes)
    assert "[exit 1]" in call(reg, "bash", command="exit 1")


def test_bash_refuses_blocked(workspace):
    reg, _ = default_registry(workspace, allow_bash=True, confirm=yes)
    assert "refused" in call(reg, "bash", command="rm notes.txt")
    assert (workspace / "notes.txt").exists()


def test_grep_finds_and_relativizes(workspace):
    reg, _ = default_registry(workspace)
    out = call(reg, "grep", pattern="needle")
    assert out.startswith("sub/deep.txt:1:")


def test_grep_no_match_is_not_an_error(workspace):
    reg, _ = default_registry(workspace)
    assert call(reg, "grep", pattern="zzzz").startswith("no matches")


def test_list_dir_hides_dotfiles(workspace):
    (workspace / ".hidden").write_text("x", encoding="utf-8")
    reg, _ = default_registry(workspace)
    assert call(reg, "list_dir") == "notes.txt\nsub/"


def test_pipeline_only_checks_each_program(workspace):
    # `grep rm` is ordinary work; `ls | rm` is not.
    assert blocked_command("ls | grep rm") is None
    assert blocked_command("ls && rm -rf sub") == "rm"
