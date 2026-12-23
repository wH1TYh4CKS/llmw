"""Stage 3 — hands, and the fence around them.

The model can do exactly what these functions expose and nothing else. That is
the whole security model of a tool-calling agent: not "the model is careful",
but "the model was never handed a knife".

Two rules hold everywhere in this file:

* **Rooted.** Every path is resolved and must land under `root`. `..`, symlinks
  and absolute paths are checked *after* resolution, because a string check
  before it is a check the filesystem gets to disagree with.
* **Truncated.** Tool output is fed straight back into the context window. An
  unbounded `cat` of a 40 MB log ends the run by filling it, so every result is
  capped and says so when it was cut.
"""
from __future__ import annotations

import os
import shlex
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from llmw.agent.tools import Registry

MAX_OUTPUT_CHARS = 4000
BASH_TIMEOUT_S = 30.0
GREP_MAX_HITS = 60

# Commands that reach outside the workspace or delete broadly. This is a
# convenience filter, not a fence: it checks program names, then the text runs in
# a full shell, so `true; rm x` or `find -delete` get through. The real control
# is that `bash` is off unless the user passes --allow-bash and answers yes to
# each command.
BLOCKED = ("sudo", "rm", "shutdown", "reboot", "mkfs", "dd", "kill", "pkill", "systemctl")


def truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    """Cap and label. The label matters: silent truncation makes a model
    confidently reason about the half of the file it never saw."""
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n… [truncated, {len(text) - limit} more chars]"


@dataclass(frozen=True)
class Workspace:
    """The fence. One directory, resolved once at construction."""

    root: Path

    @classmethod
    def at(cls, path: str | os.PathLike[str] | None = None) -> "Workspace":
        return cls(Path(path or Path.cwd()).expanduser().resolve())

    def resolve(self, relative: str) -> Path:
        """Resolve inside the root, or raise. Callers never resolve paths
        themselves — one door means one check."""
        candidate = (self.root / relative).expanduser()
        resolved = candidate.resolve()
        if resolved != self.root and self.root not in resolved.parents:
            raise ValueError(f"path escapes workspace {self.root}: {relative}")
        return resolved

    def rel(self, path: Path) -> str:
        return str(path.relative_to(self.root)) if path != self.root else "."


SEPARATORS = ("|", "||", "&&", ";", "&")


def command_words(command: str) -> list[str]:
    """The *program* of each pipeline segment, e.g. `ls | grep rm` → [ls, grep].

    Checking every word instead would refuse `grep rm notes.txt`, and refusing
    ordinary work teaches the model to route around the fence.
    """
    words = shlex.split(command)
    programs: list[str] = []
    start = True
    for word in words:
        if word in SEPARATORS:
            start = True
            continue
        if start:
            programs.append(word)
            start = False
    return programs


def blocked_command(command: str) -> str | None:
    """Name of the first blocked program in the command, if any."""
    try:
        programs = command_words(command)
    except ValueError as exc:
        return f"unparseable command ({exc})"
    for program in programs:
        if Path(program).name in BLOCKED:
            return Path(program).name
    return None


Confirm = Callable[[str], bool]


def ask_on_terminal(command: str) -> bool:
    """Show the exact command and wait for y/n. No terminal means no."""
    if not sys.stdin.isatty():
        return False
    print(f"\nagent wants to run:\n  {command}", file=sys.stderr)
    try:
        return input("run it? [y/N] ").strip().lower() in ("y", "yes")
    except EOFError:
        return False


def register_builtins(registry: Registry, workspace: Workspace, *,
                      allow_bash: bool = False, confirm: Confirm | None = None) -> Registry:
    """Bind the workspace into the tools and register them.

    `bash` is registered only with `allow_bash`, and then asks `confirm` before
    every command (a y/n on the terminal by default).

    A closure rather than a global: two agents in one process get two fences,
    and tests get a tmp_path one.
    """

    ask = confirm or ask_on_terminal

    def bash(command: str) -> str:
        """Run a shell command in the workspace and return its output. The user approves each command."""
        offender = blocked_command(command)
        if offender:
            return f"error: refused — {offender!r} is not allowed from this agent"
        if not ask(command):
            return "error: the user declined to run this command"
        try:
            proc = subprocess.run(
                command, shell=True, cwd=workspace.root, text=True,
                capture_output=True, timeout=BASH_TIMEOUT_S,
            )
        except subprocess.TimeoutExpired:
            return f"error: command exceeded {BASH_TIMEOUT_S:.0f}s and was killed"
        body = (proc.stdout or "") + (proc.stderr or "")
        status = "" if proc.returncode == 0 else f"[exit {proc.returncode}]\n"
        return truncate(status + (body.strip() or "(no output)"))

    if allow_bash:
        registry.tool(bash)

    @registry.tool
    def read_file(path: str) -> str:
        """Read a UTF-8 text file from the workspace, given a relative path."""
        try:
            target = workspace.resolve(path)
        except ValueError as exc:
            return f"error: {exc}"
        if not target.is_file():
            return f"error: not a file: {path}"
        return truncate(target.read_text(encoding="utf-8", errors="replace"))

    @registry.tool
    def grep(pattern: str, path: str = ".") -> str:
        """Search the workspace for a regex pattern; returns matching file:line: text."""
        try:
            target = workspace.resolve(path)
        except ValueError as exc:
            return f"error: {exc}"
        cmd = ["grep", "-rnI", "--exclude-dir=.git", "-e", pattern, str(target)]
        try:
            proc = subprocess.run(cmd, cwd=workspace.root, text=True,
                                  capture_output=True, timeout=BASH_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            return "error: grep timed out"
        if proc.returncode not in (0, 1):
            return truncate(f"error: {proc.stderr.strip()}")
        hits = [line.replace(f"{workspace.root}/", "") for line in proc.stdout.splitlines() if line]
        if not hits:
            return f"no matches for {pattern!r} under {path}"
        shown = hits[:GREP_MAX_HITS]
        tail = "" if len(hits) <= GREP_MAX_HITS else f"\n… [{len(hits) - GREP_MAX_HITS} more matches]"
        return truncate("\n".join(shown) + tail)

    @registry.tool
    def list_dir(path: str = ".") -> str:
        """List the entries of a directory in the workspace."""
        try:
            target = workspace.resolve(path)
        except ValueError as exc:
            return f"error: {exc}"
        if not target.is_dir():
            return f"error: not a directory: {path}"
        entries = sorted(
            f"{p.name}/" if p.is_dir() else p.name
            for p in target.iterdir() if not p.name.startswith(".")
        )
        return truncate("\n".join(entries) or "(empty)")

    return registry


def default_registry(root: str | os.PathLike[str] | None = None, *, allow_bash: bool = False,
                     confirm: Confirm | None = None) -> tuple[Registry, Workspace]:
    """The stock agent: three read-only tools rooted at `root` (default cwd).
    `allow_bash` adds a fourth, shell access, that asks before every command."""
    workspace = Workspace.at(root)
    return register_builtins(Registry(), workspace, allow_bash=allow_bash, confirm=confirm), workspace
