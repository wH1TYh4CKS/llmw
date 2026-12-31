"""Role -> model resolution and on-demand serving for the llmw tool wrappers.

One local model is best at writing patches and a different one is best at
finding bugs, and only one of them fits on the rig at a time. Rather than making
the caller remember which is loaded, a tool asks for a *role* — `edit`,
`review` — and this module puts the right model in front of it.

Config is TOML, nearest-first: `.llmw.toml` walking up from the working
directory, then `~/.config/llmw/roles.toml`. A project file overrides the global
one role by role, so a repo can redirect `review` without restating `edit`.

    [roles.edit]
    model = "Qwen/Qwen3.8-27B"
    think = false
    launch = ["--tp", "4", "--pp", "1"]

Swapping is not free: it stops whatever is currently served. That is the point
of the feature, but it is also why every swap prints what it dropped.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import tomllib

GLOBAL_CONFIG = Path.home() / ".config" / "llmw" / "roles.toml"
PROJECT_CONFIG = ".llmw.toml"
HEALTH_POLL_SECONDS = 10
HEALTH_TIMEOUT_SECONDS = 900


class RoleError(RuntimeError):
    """Configuration or serving problem the caller should print and exit on."""


@dataclass
class Role:
    """Everything a wrapper needs to talk to the right model for one job."""

    name: str
    model: str
    think: bool = False
    launch: list[str] = field(default_factory=list)
    temperature: float = 0.0
    max_tokens: int = 4096
    seed: int = 0
    passes: int = 1
    source: str = "built-in"

    def request_extras(self) -> dict:
        """Sampling knobs that belong in the request body, not the launch line."""
        # A fixed seed is what makes two sweeps of the same file comparable.
        # Without it the same prompt at temperature 0 returned 8 findings and
        # then 6, which reads as the model changing its mind when it is only
        # batching noise.
        extras: dict = {"seed": self.seed}
        if self.think:
            return extras
        # Both template families are addressed because the wrappers are pointed
        # at whichever model a project picked, not at one known engine.
        extras["chat_template_kwargs"] = {"enable_thinking": False, "thinking": False}
        return extras


def _load_toml(path: Path) -> dict:
    try:
        return tomllib.loads(path.read_text())
    except FileNotFoundError:
        return {}
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise RoleError(f"bad config {path}: {exc}") from exc


def config_chain(start: Path | None = None) -> list[Path]:
    """Config files that apply here, nearest first."""
    here = (start or Path.cwd()).resolve()
    found = [d / PROJECT_CONFIG for d in [here, *here.parents]
             if (d / PROJECT_CONFIG).is_file()]
    if GLOBAL_CONFIG.is_file():
        found.append(GLOBAL_CONFIG)
    return found


def resolve(role_name: str, start: Path | None = None) -> Role:
    """The role as the nearest config defines it.

    Nearest wins outright for a role that is defined more than once — merging
    two half-specified roles would produce a model/launch pairing that neither
    file asked for.
    """
    for path in config_chain(start):
        roles = _load_toml(path).get("roles", {})
        spec = roles.get(role_name)
        if not spec:
            continue
        if "model" not in spec:
            raise RoleError(f"{path}: role '{role_name}' has no model")
        return Role(
            name=role_name,
            model=spec["model"],
            think=bool(spec.get("think", False)),
            launch=[str(a) for a in spec.get("launch", [])],
            temperature=float(spec.get("temperature", 0.0)),
            max_tokens=int(spec.get("max_tokens", 4096)),
            seed=int(spec.get("seed", 0)),
            passes=int(spec.get("passes", 1)),
            source=str(path),
        )
    known = sorted({r for p in config_chain(start)
                    for r in _load_toml(p).get("roles", {})})
    raise RoleError(
        f"no role '{role_name}' in any config (searched: "
        f"{', '.join(str(p) for p in config_chain(start)) or 'nothing'})"
        + (f"; defined roles: {', '.join(known)}" if known else "")
    )


def status() -> dict:
    """What llmw currently has served."""
    try:
        out = subprocess.run(["llmw", "status"], capture_output=True,
                             text=True, timeout=15).stdout
        return json.loads(out)
    except (subprocess.SubprocessError, json.JSONDecodeError, FileNotFoundError):
        return {}


def endpoint() -> tuple[str, str]:
    """(base_url, api_key) straight from llmw, so the tools cannot drift."""
    import re

    try:
        env = subprocess.run(["llmw", "env"], capture_output=True,
                             text=True, timeout=15).stdout
        base = re.search(r'OPENAI_BASE_URL="([^"]+)"', env)
        key = re.search(r'OPENAI_API_KEY="([^"]+)"', env)
        if base and key:
            return base.group(1), key.group(1)
    except (subprocess.SubprocessError, FileNotFoundError):
        pass
    raise RoleError("could not read endpoint from `llmw env`")


def _wait_healthy(model: str, log) -> None:
    deadline = time.time() + HEALTH_TIMEOUT_SECONDS
    while time.time() < deadline:
        st = status()
        if st.get("healthy") and st.get("repo") == model:
            return
        if st.get("running") is False:
            raise RoleError(f"{model} stopped while coming up — check `llmw logs`")
        time.sleep(HEALTH_POLL_SECONDS)
    raise RoleError(f"{model} not healthy after {HEALTH_TIMEOUT_SECONDS}s")


def ensure_served(role: Role, *, allow_swap: bool = True, log=sys.stderr) -> None:
    """Put this role's model in front of the caller, swapping if it has to.

    A swap stops the model currently answering, which may belong to something
    else on this box, so it is announced rather than done quietly.
    """
    st = status()
    if st.get("healthy") and st.get("repo") == role.model:
        return

    if not allow_swap:
        raise RoleError(
            f"role '{role.name}' wants {role.model} but "
            f"{st.get('repo') or 'nothing'} is served (--no-swap given)"
        )

    if st.get("repo") and st["repo"] != role.model:
        print(f"# swapping out {st['repo']} for role '{role.name}'", file=log)
    print(f"# serving {role.model} ({role.source})", file=log)

    cmd = ["llmw", "use", role.model, *role.launch]
    started = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RoleError(f"`{' '.join(cmd)}` failed: {(proc.stderr or proc.stdout)[-300:]}")
    _wait_healthy(role.model, log)
    print(f"# ready in {time.time() - started:.0f}s", file=log)
