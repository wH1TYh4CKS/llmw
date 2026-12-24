"""Token helpers: constant-time match and masking of a launch command."""
from __future__ import annotations

from llmw import tokens

KEY = "sk-llmw-made-up-key"


def test_mask_args_hides_the_value_after_either_flag():
    assert tokens.mask_args(["--port", "1", "--api-key", KEY, "-x"]) == ["--port", "1", "--api-key", "***", "-x"]
    assert tokens.mask_args(["--api_key", KEY]) == ["--api_key", "***"]


def test_mask_args_hides_the_joined_form():
    assert tokens.mask_args([f"--api-key={KEY}", f"--api_key={KEY}"]) == ["--api-key=***", "--api_key=***"]


def test_mask_args_leaves_the_input_alone():
    args = ["--api-key", KEY]
    tokens.mask_args(args)
    assert args == ["--api-key", KEY]


def test_mask_env_hides_only_key_variables():
    env = {"VLLM_API_KEY": KEY, "LLAMA_API_KEY": KEY, "CUDA_VISIBLE_DEVICES": "0"}
    assert tokens.mask_env(env) == {"VLLM_API_KEY": "***", "LLAMA_API_KEY": "***", "CUDA_VISIBLE_DEVICES": "0"}
    assert tokens.mask_env(None) == {}


def test_token_matches(monkeypatch):
    monkeypatch.setattr(tokens, "get_api_token", lambda *a, **k: KEY)
    assert tokens.token_matches(KEY)
    for bad in ("", KEY + "x", KEY[:-1], "sk-llmw-mäde-up-key", "\ud800"):
        assert not tokens.token_matches(bad)
