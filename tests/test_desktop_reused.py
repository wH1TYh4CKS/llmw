"""An old server number that another program has now, as a thread or with a work folder nobody can read.

The other programs are sleeping stand-ins; every call that would touch the system is replaced.
"""
from __future__ import annotations

import shutil
import subprocess
import sys

import pytest

from llmw import cli, preempt
from llmw.backends import base
from tests.test_desktop import stack, system  # noqa: F401  (fixtures)
from tests.test_desktop_rework import OTHER_BOOT, active, owe_desktop, start_time

POPEN = subprocess.Popen  # Stack replaces subprocess.Popen; these stand-ins need the real one
THREAD = ("import threading, time\n"
          "t = threading.Thread(target=time.sleep, args=(60,), daemon=True); t.start()\n"
          "print(t.native_id, flush=True); time.sleep(60)")
NODUMP = ("import ctypes, os, time\n"
          "assert ctypes.CDLL(None).prctl(4, 0, 0, 0, 0) == 0\n"  # PR_SET_DUMPABLE = 0
          "print(os.getpid(), flush=True); time.sleep(60)")


@pytest.fixture
def program():
    """Start an unrelated program; (the process, the number that now is the old server's)."""
    procs = []

    def start(kind, cwd="/", extra=()):
        p = POPEN([sys.executable, "-c", THREAD if kind == "thread" else NODUMP, *extra],
                             cwd=cwd, stdout=subprocess.PIPE, start_new_session=True, text=True)
        procs.append(p)
        number = int(p.stdout.readline())
        assert (number != p.pid) == (kind == "thread")
        return p, number

    yield start
    for p in procs:
        p.kill()
        p.wait()
        p.stdout.close()


def write_state(stack, number, record):
    """"upgrade": the bare number of an older version. "reboot": a record of an earlier boot."""
    text = str(number) if record == "upgrade" else f"{number} {OTHER_BOOT} 12345"
    (stack.run / "serve.pid").write_text(text)
    stack.active_file.write_text(active(number))


@pytest.mark.parametrize("command", ["use", "use --preempt", "stop", "stop --restore"])
@pytest.mark.parametrize("record", ["upgrade", "reboot"])
@pytest.mark.parametrize("kind", ["thread", "nodump"])
def test_an_old_number_of_another_program_does_not_block(capsys, stack, system, program, kind, record, command):
    repo = stack.vllm_model()
    other, number = program(kind)
    if command == "use --preempt":
        argv = ["use", repo, "--preempt", "--no-wait"]
    else:
        system.cards = []
        argv = ["use", repo, "--no-wait"] if command == "use" else command.split()
    if command == "stop --restore":
        owe_desktop(system)
    write_state(stack, number, record)
    code = cli.main(argv)
    out, err = capsys.readouterr()
    assert code == 0, err
    assert other.poll() is None and "kill " not in out + err
    assert len(stack.started) == (command.startswith("use"))
    if command == "stop --restore":
        assert system.asked == ["start"]


@pytest.mark.parametrize("record", ["upgrade", "reboot"])
@pytest.mark.parametrize("kind", ["thread", "nodump"])
@pytest.mark.parametrize("why", ["a model server", "no command line"])
def test_a_number_that_may_be_a_model_server_still_blocks(
        monkeypatch, capsys, stack, system, program, why, kind, record):
    if why == "no command line" and kind == "thread":
        pytest.skip("a thread's work folder can be read")
    system.cards = []
    repo = stack.vllm_model()
    other, number = program(kind, extra=["llama-server"] if why == "a model server" else [])
    if why == "no command line":
        monkeypatch.setattr(base, "_argv", lambda n: [])
    write_state(stack, number, record)
    assert cli.main(["use", repo, "--no-wait"]) == 1
    assert cli.main(["stop"]) == 1
    assert other.poll() is None and stack.started == [] and (stack.run / "serve.pid").exists()
    assert "kill " not in capsys.readouterr().err


def test_a_thread_is_judged_by_its_program(capsys, stack, system, program):
    system.cards = []
    other, number = program("thread", cwd=stack.run)
    write_state(stack, number, "upgrade")
    assert cli.main(["stop"]) == 1
    assert other.poll() is None and f"ps -fp {other.pid};" in capsys.readouterr().err


@pytest.mark.skipif(not shutil.which("ps"), reason="no ps")
def test_the_printed_check_line_shows_the_program_of_a_thread(capsys, stack, system, program):
    other, number = program("thread", cwd=stack.run)
    write_state(stack, number, "upgrade")
    preempt.restore(verbose=False)
    cli.main(["stop"])
    line = capsys.readouterr().err.split("check with: ")[1].split(";")[0]
    with POPEN(line.split(), stdout=subprocess.PIPE, text=True) as ps:
        shown = ps.communicate()[0]
    assert ps.returncode == 0 and str(other.pid) in shown
