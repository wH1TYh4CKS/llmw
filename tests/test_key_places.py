"""Only `env`, `token show` and `token rotate` put the API key on screen.

Every command and subcommand runs here with a made-up key; `sweep` fails if the
parser grows one that has no line in CALLS.
"""
from __future__ import annotations

import argparse
import subprocess

import pytest
import requests

from llmw import chat, cli, downloader, hub_search, service, tokens
from llmw.agent import builtins
from llmw.agent.tools import ToolCall
from tests._stack import KEY, Stack

ASKED_FOR = {("env",), ("env", "--bash"), ("env", "--fish"), ("token", "show"), ("token", "rotate")}
REPO = "org/vmodel"
REAL_POPEN = subprocess.Popen  # before the stack swaps it
CALLS = [
    ("doctor",), ("hw",), ("monitor", "--once"),
    ("env",), ("env", "--bash"), ("env", "--fish"),
    ("token", "show"), ("token", "rotate"), ("token", "set-hf", "hf_x"),
    ("pull", REPO), ("list",), ("list", "--json"), ("search", "q"), ("search", "q", "--json"),
    ("info", REPO), ("plan", REPO), ("ask-claude", REPO),
    ("use", REPO, "--dry-run"), ("use", REPO, "--no-wait"), ("status",), ("logs",),
    ("stop",), ("remove", REPO), ("refresh",), ("refresh", REPO),
    ("daemon",), ("daemon", "--detach"), ("down",), ("tui",),
    ("chat", "hi"), ("chat",), ("agent", "hi"), ("agent",), ("agent", "--pinball", "hi"),
    ("service", "install"), ("service", "uninstall"), ("service", "status"),
    ("service", "logs"), ("service", "logs", "-f"),
]


@pytest.fixture
def stack(monkeypatch, tmp_path):
    s = Stack(monkeypatch, tmp_path)
    yield s
    s.stop()


@pytest.fixture
def offline(stack, monkeypatch, tmp_path):
    """Nothing outside the test: no systemd, no journal, no Hub, no model server."""
    repo = stack.vllm_model()
    (stack.logs / "vllm-1.log").write_text(f"api_key={KEY}\n")

    real_run = subprocess.run

    def run(cmd, *a, **kw):
        if cmd[0] not in ("journalctl", "systemctl", "loginctl") and "-c" not in cmd:
            return real_run(cmd, *a, **kw)
        out = f"daemon said {KEY}\n" if cmd[0] == "journalctl" else "active\n"
        if cmd[0] == "journalctl" and not kw.get("capture_output") and kw.get("stdout") is None:
            print(out, end="")  # an inherited terminal
        return subprocess.CompletedProcess(cmd, 0, out, "")

    class Journal:
        def __init__(self, cmd, *a, **kw):
            self.stdout = iter([f"daemon said {KEY}\n"])

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    real_popen = subprocess.Popen

    def popen(cmd, *a, **kw):
        return (Journal if cmd[0] == "journalctl" else real_popen)(cmd, *a, **kw)

    def echoed(*a, **kw):
        resp = requests.Response()
        resp.status_code = 500
        resp._content = f"bad request from Bearer {KEY}".encode()
        raise requests.HTTPError(response=resp)

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.setattr(service.shutil, "which", lambda _: "/bin/true")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setattr(tokens, "HF_TOKEN_PATH", tmp_path / "hf")
    monkeypatch.setattr(downloader, "ensure_downloaded", lambda *a, **kw: cli.catalog.get(repo))
    monkeypatch.setattr(hub_search, "search", lambda *a, **kw: ([], {}))
    monkeypatch.setattr(cli, "_daemon_detach", lambda: 0)
    monkeypatch.setattr(cli, "_tui_preflight", lambda **kw: (1, "no daemon"))
    monkeypatch.setattr("llmw.daemon.run", lambda **kw: None)
    monkeypatch.setattr(chat, "_active_repo", lambda client: repo)
    monkeypatch.setattr(chat, "_stream_chat", echoed)
    monkeypatch.setattr("llmw.agent.console.preflight", lambda cfg=None: None)
    monkeypatch.setattr("builtins.input", lambda *a, lines=iter(["hi", "/exit"]): next(lines))
    return stack


def test_sweep_covers_every_command():
    sub = next(a for a in cli.build_parser()._actions if isinstance(a, argparse._SubParsersAction))
    assert set(sub.choices) == {c[0] for c in CALLS}
    for name, parser in sub.choices.items():
        for action in parser._actions:
            if action.dest == "action":
                assert set(action.choices) == {c[1] for c in CALLS if c[0] == name}


@pytest.mark.parametrize("argv", CALLS, ids=" ".join)
def test_only_the_asked_for_commands_show_the_key(offline, capsys, argv):
    try:
        cli.main(list(argv))
    except SystemExit:
        pass
    out = "".join(capsys.readouterr())
    if argv == ("token", "rotate"):
        assert tokens.get_api_token() in out
    elif argv in ASKED_FOR:
        assert KEY in out
    else:
        assert KEY not in out


def test_doctor_says_set(offline, capsys):
    cli.main(["doctor"])
    out = capsys.readouterr().out
    assert "API key:             *** (set)\n" in out
    assert "api token" in out and "prefix=" not in out


def test_doctor_says_not_set(offline, capsys, monkeypatch):
    monkeypatch.setattr(tokens, "get_api_token", lambda *a, **kw: "")
    cli.main(["doctor"])
    assert "API key:             not set\n" in capsys.readouterr().out


@pytest.mark.parametrize("call", [
    ("read_file", {"path": "api_token"}),
    ("grep", {"pattern": "sk-"}),
])
def test_agent_tools_hand_out_no_key(stack, monkeypatch, call):
    monkeypatch.setattr(subprocess, "Popen", REAL_POPEN)
    registry, _ = builtins.default_registry(stack.data)
    result = registry.dispatch(ToolCall("1", *call))
    assert result.ok and KEY not in result.content and "***" in result.content
