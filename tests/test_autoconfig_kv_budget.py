"""The context budget must count only the cards the model is placed on."""
from __future__ import annotations

import re

from llmw import autoconfig
from llmw.catalog import ModelEntry
from llmw.hardware import GPUInfo, HardwareProfile


def _hw(n: int = 4) -> HardwareProfile:
    peers = {0: [2], 1: [3], 2: [0], 3: [1]}
    gpus = [GPUInfo(i, "RTX 3090", f"u{i}", 24.0, 23.4, (8, 6), peers[i]) for i in range(n)]
    return HardwareProfile(gpus, "580", "12.9", 16, 64.0, 50.0)


def _model(size: float) -> ModelEntry:
    return ModelEntry(repo="o/m", quantization="awq", size_gb=size, context_length=262144,
                      local_path="/m")


def test_budget_scales_with_the_cards_used():
    hw, model = _hw(), _model(29.0)
    four = autoconfig._estimate_kv_cache_budget_tokens(hw, model)
    two = autoconfig._estimate_kv_cache_budget_tokens(hw, model, gpus=2)
    assert two < four
    headroom = autoconfig.VRAM_HEADROOM_GB
    expect = int(max(0.0, 23.4 * 2 - headroom * 2 - 29.0) * 0.92 * 4096)
    assert two == expect


def test_plan_on_one_pair_uses_the_two_card_budget():
    launch = autoconfig.plan(_hw(), _model(29.0))
    assert launch.env["CUDA_VISIBLE_DEVICES"] == "0,2"
    budget = int(re.search(r"KV-budget=(\d+)", " ".join(launch.explanation)).group(1))
    assert budget == autoconfig._estimate_kv_cache_budget_tokens(_hw(), _model(29.0), gpus=2)
