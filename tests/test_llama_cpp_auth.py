"""Every llama.cpp plan must carry the API key, or refuse to listen on the network."""
from __future__ import annotations

from pathlib import Path

import pytest

from llmw import autoconfig
from llmw.catalog import ModelEntry
from llmw.hardware import GPUInfo, HardwareProfile

KEY = "sk-llmw-test-key"
GGUF = Path("/models/m/model.gguf")


def _hw() -> HardwareProfile:
    gpus = [GPUInfo(i, "RTX 3090", f"u{i}", 24.0, 23.0, (8, 6), []) for i in range(2)]
    return HardwareProfile(gpus, "580", "12.9", 16, 64.0, 50.0)


# (runtime, profile): every route through plan_llama_cpp
CASES = [
    ("python", None),
    ("native", None),
    ("native", "tq3"),
    ("native", "laguna"),
    ("native", "ornith"),
    ("native", "euryale"),
]


def _plan(runtime, profile, overrides):
    entry = ModelEntry(
        repo="o/m", size_gb=10.0, runtime=runtime, launch_profile=profile,
        context_length=8192, binary="/bin/true" if runtime == "native" else None,
    )
    return autoconfig.plan_llama_cpp(_hw(), entry, GGUF, overrides=dict(overrides))


def _has_key(launch) -> bool:
    flag = {"--api-key", "--api_key"}
    return launch.env.get("LLAMA_API_KEY") == KEY or any(
        a in flag and launch.args[i + 1] == KEY for i, a in enumerate(launch.args[:-1]))


@pytest.mark.parametrize("runtime,profile", CASES)
def test_network_plan_carries_the_key(runtime, profile):
    launch = _plan(runtime, profile, {"api_key": KEY, "host": "0.0.0.0"})
    assert _has_key(launch)


@pytest.mark.parametrize("runtime,profile", CASES)
def test_network_plan_without_key_is_refused(runtime, profile):
    with pytest.raises(ValueError, match="api key"):
        _plan(runtime, profile, {"host": "0.0.0.0"})
    with pytest.raises(ValueError, match="api key"):
        _plan(runtime, profile, {"host": "0.0.0.0", "api_key": ""})


@pytest.mark.parametrize("runtime,profile", CASES)
def test_loopback_without_key_is_allowed(runtime, profile):
    launch = _plan(runtime, profile, {"host": "127.0.0.1"})
    assert not _has_key(launch)
