"""systemd --user service install/uninstall for the admin daemon.

Linux only. Writes ~/.config/systemd/user/llmw-daemon.service, runs
`systemctl --user daemon-reload` + `enable --now`. Tries to set
`loginctl enable-linger $USER` so the service survives logout (requires sudo
on most distros — we warn rather than fail).
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

SERVICE_NAME = "llmw-daemon.service"


def _unit_path() -> Path:
    base = Path(os.environ.get("XDG_CONFIG_HOME") or (Path.home() / ".config"))
    return base / "systemd" / "user" / SERVICE_NAME


def _venv_python() -> str:
    return sys.executable


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def render_unit() -> str:
    return f"""[Unit]
Description=llmw admin daemon (FastAPI control plane)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
ExecStart={_venv_python()} -m llmw.daemon
WorkingDirectory={_repo_root()}
Environment=PYTHONUNBUFFERED=1
Restart=on-failure
RestartSec=3
StandardOutput=journal
StandardError=journal
# Only kill the daemon main process — leave vLLM child running across daemon
# restarts. On daemon re-up, recover.reconcile_on_startup() will adopt the
# still-listening vLLM. Use `llmw stop` to explicitly tear vLLM down.
KillMode=process
TimeoutStopSec=10

[Install]
WantedBy=default.target
"""


def _run(cmd: list[str], check: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, check=check)


def _systemctl(*args: str) -> subprocess.CompletedProcess:
    return _run(["systemctl", "--user", *args])


def _linger_enabled() -> bool:
    user = os.environ.get("USER") or ""
    if not user:
        return False
    r = _run(["loginctl", "show-user", user, "--property=Linger", "--value"])
    return r.stdout.strip().lower() == "yes"


def install() -> dict:
    if shutil.which("systemctl") is None:
        raise RuntimeError("systemctl not found — systemd required for `llmw service install`")
    path = _unit_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_unit(), encoding="utf-8")
    reload_r = _systemctl("daemon-reload")
    enable_r = _systemctl("enable", "--now", SERVICE_NAME)
    linger = _linger_enabled()
    status_r = _systemctl("is-active", SERVICE_NAME)
    return {
        "unit_path": str(path),
        "daemon_reload": reload_r.returncode == 0,
        "enable_now": enable_r.returncode == 0,
        "enable_stderr": enable_r.stderr.strip(),
        "is_active": status_r.stdout.strip(),
        "linger_enabled": linger,
        "linger_hint": None if linger else (
            f"Run once as root for boot-survival: `sudo loginctl enable-linger {os.environ.get('USER','')}`"
        ),
    }


def uninstall() -> dict:
    disable_r = _systemctl("disable", "--now", SERVICE_NAME)
    path = _unit_path()
    removed = False
    if path.exists():
        path.unlink()
        removed = True
    reload_r = _systemctl("daemon-reload")
    return {
        "disabled": disable_r.returncode == 0,
        "unit_removed": removed,
        "daemon_reload": reload_r.returncode == 0,
    }


def status() -> dict:
    is_active = _systemctl("is-active", SERVICE_NAME).stdout.strip()
    is_enabled = _systemctl("is-enabled", SERVICE_NAME).stdout.strip()
    return {
        "service": SERVICE_NAME,
        "active": is_active,
        "enabled": is_enabled,
        "unit_path": str(_unit_path()),
        "unit_exists": _unit_path().exists(),
        "linger": _linger_enabled(),
    }
