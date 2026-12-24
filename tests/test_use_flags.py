"""`use`: a dry run downloads nothing, --preempt is never silent, a failed start gives the desktop back.

Preempt, restore, download and the daemon are replaced calls; hardware comes from a stand-in.
"""
from __future__ import annotations

import sys

import pytest

from llmw import catalog, cli, downloader, hardware, preempt
from llmw.catalog import ModelEntry
from tests._stack import Stack


@pytest.fixture
def stack(monkeypatch, tmp_path):
    stack = Stack(monkeypatch, tmp_path)
    yield stack
    stack.stop()


@pytest.fixture
def calls(monkeypatch):
    seen: list[str] = []
    for owner, name in ((downloader, "ensure_downloaded"), (preempt, "preempt"), (preempt, "restore")):
        monkeypatch.setattr(owner, name, lambda *a, name=name, **kw: seen.append(name))
    return seen


def test_dry_run_of_a_missing_model_downloads_nothing(capsys, stack, calls):
    catalog.upsert(ModelEntry(repo="org/known", size_gb=93.5, local_path=str(stack.models / "gone")))
    for repo, size in (("org/absent", "size unknown"), ("org/known", "about 93.5 GB")):
        assert cli.main(["use", repo, "--dry-run", "--preempt"]) == 1
        captured = capsys.readouterr()
        assert captured.err.count("\n") == 1 and captured.out == ""
        assert f"{repo} is not downloaded" in captured.err and size in captured.err
    assert calls == [] and stack.started == []


def test_preempt_with_the_daemon_is_not_silent(monkeypatch, capsys, stack, calls):
    served: list[str] = []

    class Daemon:
        def serve(self, repo, **kwargs):
            served.append(repo)
            return {"healthy": True}

    monkeypatch.setattr(cli, "_client", Daemon)
    assert cli.main(["use", "org/model", "--preempt"]) == 0
    err = capsys.readouterr().err
    assert err.count("\n") == 1 and "--preempt does nothing" in err and "llmw down" in err
    assert served == ["org/model"] and calls == []


def test_desktop_is_back_before_the_second_hardware_error(monkeypatch, capsys, stack, calls):
    repo = stack.vllm_model()
    detect = hardware.detect  # Stack's stand-in
    reads: list[int] = []

    def read_once():
        reads.append(1)
        if len(reads) > 1:
            raise RuntimeError("gone after preempt")
        return detect()

    monkeypatch.setattr(hardware, "detect", read_once)
    monkeypatch.setattr(preempt, "preempt", lambda **kw: preempt.PreemptRecord(ts=0.0))
    monkeypatch.setattr(preempt, "restore", lambda **kw: print("RESTORED", file=sys.stderr))
    assert cli.main(["use", repo, "--preempt"]) == 1
    assert capsys.readouterr().err == "RESTORED\nNo NVIDIA card can be read: gone after preempt\n"
    assert stack.started == []
