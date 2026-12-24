"""Seek-tail mechanics. Real files under tmp_path; no daemon, no model.

Every case here is a way the naive version goes wrong: replaying a whole log
each tick, replaying the *previous run's* log after a redeploy, or seeking past
the end of a rotated file.
"""
from __future__ import annotations

from llmw.tui import logtail
from llmw.tui.models import LogTail


def write(path, text: str) -> str:
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_split_lines_treats_carriage_returns_as_line_breaks():
    # vLLM's tqdm bars overwrite one line with \r; each state is its own line.
    assert logtail.split_lines("a\rb\nc") == ("a", "b", "c")


def test_split_lines_drops_blank_lines():
    assert logtail.split_lines("a\n\n  \nb") == ("a", "b")


def test_read_from_returns_everything_on_a_zero_offset(tmp_path):
    path = write(tmp_path / "vllm.log", "one\ntwo\n")
    lines, offset = logtail.read_from(path, 0)
    assert lines == ("one", "two")
    assert offset == len("one\ntwo\n")


def test_read_from_returns_only_the_new_bytes(tmp_path):
    file = tmp_path / "vllm.log"
    path = write(file, "one\n")
    _, offset = logtail.read_from(path, 0)
    file.write_text("one\ntwo\n", encoding="utf-8")
    lines, new_offset = logtail.read_from(path, offset)
    assert lines == ("two",)
    assert new_offset > offset


def test_read_from_returns_nothing_when_the_file_has_not_grown(tmp_path):
    path = write(tmp_path / "vllm.log", "one\n")
    _, offset = logtail.read_from(path, 0)
    assert logtail.read_from(path, offset) == ((), offset)


def test_read_from_resets_when_the_file_shrank(tmp_path):
    """A rotated or replaced log must not be seeked past its own end."""
    file = tmp_path / "vllm.log"
    path = write(file, "a" * 100 + "\n")
    _, offset = logtail.read_from(path, 0)
    file.write_text("short\n", encoding="utf-8")
    lines, new_offset = logtail.read_from(path, offset)
    assert lines == ("short",)
    assert new_offset == len("short\n")


def test_read_from_caps_the_window(tmp_path):
    path = write(tmp_path / "vllm.log", "\n".join(f"line{i}" for i in range(500)) + "\n")
    lines, _ = logtail.read_from(path, 0, window=64)
    assert lines
    assert sum(len(line) for line in lines) <= 64 + 16


def test_read_from_on_a_missing_file_is_not_an_error(tmp_path):
    assert logtail.read_from(str(tmp_path / "nope.log"), 0) == ((), 0)


def test_advance_returns_none_without_a_path():
    assert logtail.advance(None, None) is None


def test_advance_accumulates_across_ticks(tmp_path):
    file = tmp_path / "vllm.log"
    path = write(file, "one\n")
    tail = logtail.advance(None, path)
    file.write_text("one\ntwo\n", encoding="utf-8")
    tail = logtail.advance(tail, path)
    assert tail.lines == ("one", "two")


def test_advance_keeps_only_the_last_n_lines(tmp_path):
    path = write(tmp_path / "vllm.log", "\n".join(str(i) for i in range(100)) + "\n")
    tail = logtail.advance(None, path, keep=5)
    assert len(tail.lines) == 5
    assert tail.lines[-1] == "99"


def test_advance_resets_the_offset_when_the_path_changes(tmp_path):
    """`log_path` is new per launch. Carrying the old offset would skip the
    head of the new log; carrying the old *lines* would show the previous run's
    'healthy' messages as if they were this deploy's."""
    first = write(tmp_path / "vllm-1.log", "old run\n")
    tail = logtail.advance(None, first)
    assert tail.offset > 0

    second = write(tmp_path / "vllm-2.log", "new run\n")
    tail = logtail.advance(tail, second)
    assert tail.path == second
    assert tail.lines == ("new run",)


def test_advance_returns_the_same_tail_when_nothing_changed(tmp_path):
    path = write(tmp_path / "vllm.log", "one\n")
    tail = logtail.advance(None, path)
    again = logtail.advance(tail, path)
    assert again.lines == tail.lines
    assert again.offset == tail.offset


def test_is_readable_false_for_missing_and_none(tmp_path):
    assert logtail.is_readable(None) is False
    assert logtail.is_readable(str(tmp_path / "nope.log")) is False


def test_is_readable_true_for_a_real_file(tmp_path):
    assert logtail.is_readable(write(tmp_path / "vllm.log", "x")) is True


def test_advance_starts_from_a_fresh_tail_for_an_unseen_path(tmp_path):
    path = write(tmp_path / "vllm.log", "one\n")
    stale = LogTail(path="/somewhere/else.log", lines=("stale",), offset=999)
    tail = logtail.advance(stale, path)
    assert "stale" not in tail.lines


def test_read_from_holds_a_line_until_its_end_arrives(tmp_path):
    file = tmp_path / "vllm.log"
    path = write(file, "one\nhalf sk-llmw-made-up")
    lines, offset = logtail.read_from(path, 0)
    assert lines == ("one",)
    assert offset == len("one\n")
    assert logtail.read_from(path, offset) == ((), offset)
    write(file, "one\nhalf sk-llmw-made-up-key done\n")
    lines, _ = logtail.read_from(path, offset)
    assert lines == ("half sk-llmw-made-up-key done",)


def test_advance_shows_a_last_line_without_line_end_when_final(tmp_path):
    path = write(tmp_path / "vllm.log", "one\nlast words")
    tail = logtail.advance(None, path)
    assert tail.lines == ("one",)
    tail = logtail.advance(tail, path, final=True)
    assert tail.lines == ("one", "last words")


def test_read_from_drops_a_line_cut_by_the_window(tmp_path):
    """The window may begin inside a key; that rest of a line is not shown."""
    path = write(tmp_path / "vllm.log", "x sk-llmw-made-up-key\nlast\n")
    lines, _ = logtail.read_from(path, 0, window=12)
    assert lines == ("last",)
