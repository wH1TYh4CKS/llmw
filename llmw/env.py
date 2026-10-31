"""LD_LIBRARY_PATH helper.

The /home/user/.venv has nvidia-* wheels for CUDA 12.9, but the system has
CUDA 12.8 in /usr/local/cuda-12.8/lib64 which gets searched first. We prepend
the wheel lib dirs so vLLM's torch finds the matching libnvJitLink.so.12.

This is exported into the env of any vLLM subprocess; the llmw daemon itself
does not import torch and so doesn't need it.
"""
from __future__ import annotations

import glob
import os
import sys


def _wheel_lib_dirs() -> list[str]:
    site_packages: list[str] = [p for p in sys.path if p.endswith("site-packages")]
    dirs: set[str] = set()
    for sp in site_packages:
        for path in glob.glob(os.path.join(sp, "nvidia", "*", "lib")):
            if os.path.isdir(path):
                dirs.add(path)
    return sorted(dirs)


def build_subprocess_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    wheel = ":".join(_wheel_lib_dirs())
    if wheel:
        existing = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{wheel}:{existing}" if existing else wheel
    # vLLM JIT-compiles CUDA kernels via ninja/cmake which it looks up by name on
    # PATH. Under systemd the daemon's PATH may not include the venv bin where
    # `ninja`, `cmake`, `nvcc` etc. live. Prepend it.
    venv_bin = os.path.dirname(sys.executable)
    path_parts = env.get("PATH", "").split(":") if env.get("PATH") else []
    if venv_bin and venv_bin not in path_parts:
        env["PATH"] = f"{venv_bin}:{env.get('PATH', '')}"
    if extra:
        env.update(extra)
    return env
