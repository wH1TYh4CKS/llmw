"""Heuristic vLLM launch-arg generator.

Inputs: HardwareProfile + ModelEntry.
Output: list[str] of CLI args for `python -m vllm.entrypoints.openai.api_server`.

Rules (all empirical, all overridable via overrides arg):
- tensor-parallel-size = GPU count when model is large or quantized; else 1.
- dtype: bfloat16 on Ampere+ if model didn't ship pre-quantized in a fixed dtype.
- gpu-memory-utilization: clamp(free/total - headroom, MIN, MAX).
- max-model-len: take min(model config max, KV-cache budget estimate).
- kv-cache-dtype: fp8 only if compute capability >= 8.9, else auto.
- quantization: pass-through if catalog says awq/gptq; vLLM auto-detects most.

If a model is unfamiliar, callers can opt into ask_claude=True which returns
a printable prompt the user pastes to Claude; we don't auto-call any API.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from llmw.catalog import ModelEntry
from llmw.config import (
    BIND_HOST,
    GPU_UTIL_MAX,
    GPU_UTIL_MIN,
    GPU_UTIL_PP_CAP,
    SERVE_PORT,
    VRAM_HEADROOM_GB,
)
from llmw.hardware import HardwareProfile
from llmw.tokens import mask_args, mask_env


@dataclass
class LaunchPlan:
    args: list[str]
    env: dict[str, str] = field(default_factory=dict)
    binary: str | None = None
    explanation: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "args": mask_args(self.args), "env": mask_env(self.env), "binary": self.binary,
            "explanation": self.explanation, "warnings": self.warnings,
        }


def _nvlink_pairs(hw: HardwareProfile) -> list[list[int]]:
    """Group GPU indices by NVLink connectivity. Returns list of pairs/groups.
    Singletons (GPUs with no NVLink peer) become single-element lists."""
    seen: set[int] = set()
    groups: list[list[int]] = []
    for g in hw.gpus:
        if g.index in seen:
            continue
        group = sorted({g.index, *g.nvlink_peers})
        seen.update(group)
        groups.append(group)
    return groups


def _nvlink_remap(hw: HardwareProfile) -> tuple[list[int] | None, int, int]:
    """If GPUs form ≥2 equal-size NVLink groups, return (visible-device order,
    pair_size, num_pairs). Order interleaves pairs so vLLM ranks 0..tp-1 land
    inside the first pair, etc."""
    groups = _nvlink_pairs(hw)
    if len(groups) < 2:
        return None, 0, 0
    sizes = {len(g) for g in groups}
    if len(sizes) != 1:
        return None, 0, 0
    pair_size = sizes.pop()
    if pair_size < 2:
        return None, 0, 0
    order: list[int] = []
    for g in groups:
        order.extend(g)
    return order, pair_size, len(groups)


def _estimate_kv_cache_budget_tokens(hw: HardwareProfile, model: ModelEntry,
                                     gpus: int | None = None) -> int:
    """Very rough: assume KV bytes/token ~= 2 * hidden_size * n_layers. We don't
    have model.json here so we fall back to a coarse heuristic by VRAM headroom.

    fp8 KV cache (default) halves per-token bytes vs fp16 → ~4096 tokens/GB.
    Returns a *cap* in tokens. Hard ceiling = 262144 (Qwen3-Next native).
    """
    # Only the cards the model is placed on hold its KV cache.
    n = min(gpus or hw.gpu_count, hw.gpu_count)
    free_total = hw.vram_free_per_gpu_gb * n
    free_aggregate = max(0.0, free_total - VRAM_HEADROOM_GB * n)
    weight_gb = float(model.size_gb or 0)
    available_for_kv = max(0.0, free_aggregate - weight_gb)
    kv_gb = available_for_kv * 0.92
    cap = int(kv_gb * 4096)
    if cap < 4096:
        return 4096
    if cap > 262144:
        return 262144
    return cap


def _gpu_memory_utilization(hw: HardwareProfile) -> float:
    if not hw.gpus:
        return GPU_UTIL_MAX
    util = (hw.vram_free_per_gpu_gb - VRAM_HEADROOM_GB) / hw.vram_total_per_gpu_gb
    return max(GPU_UTIL_MIN, min(GPU_UTIL_MAX, round(util, 2)))


def _reasoning_parser_for(model: ModelEntry) -> str | None:
    """Pick the vLLM reasoning parser that splits thinking out of `content`.

    Without one, a thinking model narrates its deliberation into the reply and
    the caller sees an essay where it asked for an answer — the model looks
    broken when only the plumbing is. vLLM registers these lazily
    (`vllm/reasoning/__init__.py`); returning a name it does not know makes the
    server refuse to start, so only map families that are actually registered.
    Returns None when nothing matches, which is the parserless status quo.
    """
    repo = model.repo.lower()
    fam = (model.family or "").lower()
    if "qwen3" in repo or fam == "qwen3":
        return "qwen3"
    if "deepseek-r1" in repo or "deepseek-v3" in repo:
        return "deepseek_r1"
    if "glm-4.5" in repo or "glm45" in repo:
        return "glm45"
    if "minimax-m2" in repo:
        return "minimax_m2"
    return None


def _tool_call_parser_for(model: ModelEntry) -> str | None:
    """Pick vLLM tool-call parser for OpenAI-compatible tool calls.

    Enables Cursor/aider/Cline tool-using flows. Reference: vLLM docs +
    club-3090/docs/DUAL_CARD.md (uses qwen3_coder parser).
    Returns None if no good match — let vLLM stay parserless.
    """
    # Catalog may already carry an HF-inferred parser (from chat_template).
    if model.tool_call_parser:
        return model.tool_call_parser
    repo = model.repo.lower()
    fam = (model.family or "").lower()
    if "qwen3-coder" in repo or "qwen2.5-coder" in repo or "qwen3.6" in repo:
        return "qwen3_coder"
    if "hermes" in repo:
        return "hermes"
    if "llama-3" in repo or "llama-3.3" in repo or "llama-3.1" in repo or fam == "llama":
        return "llama3_json"
    if "mistral" in repo or "mixtral" in repo or fam == "mistral":
        return "mistral"
    if "deepseek" in repo or fam == "deepseek":
        return "hermes"  # DeepSeek-Coder uses Hermes-compatible tool schema
    if "phi-3" in repo or "phi3" in repo:
        return "phi3"
    if "granite" in repo:
        return "granite"
    return None


def _dtype_for(hw: HardwareProfile, model: ModelEntry) -> str | None:
    if model.quantization in ("awq", "gptq", "fp8", "bitsandbytes"):
        return None  # vLLM picks compute dtype from quant config
    if not hw.is_ampere_or_older:
        return "bfloat16"
    return "bfloat16"  # Ampere supports bf16


def _min_compute_capability(hw: HardwareProfile) -> tuple[int, int]:
    if not hw.gpus:
        return (0, 0)
    return min(g.compute_capability for g in hw.gpus)


def _quantization_arg(hw: HardwareProfile, quant: str | None) -> str | None:
    """Map raw catalog quant label to vLLM --quantization value.

    Plain `gptq` kernel rejects bfloat16 and vLLM itself warns to switch to
    gptq_marlin. Marlin is faster and dtype-flexible on supported GPUs.
    gptq_marlin requires CC>=7.5; awq_marlin requires CC>=8.0.
    """
    if quant is None:
        return None
    q = quant.lower()
    cc = _min_compute_capability(hw)
    if q == "gptq" and cc >= (7, 5):
        return "gptq_marlin"
    if q == "awq" and cc >= (8, 0):
        return "awq_marlin"
    return q


# Valid TP values per family — attention head count must divide TP evenly;
# vLLM replicates fractional KV heads internally (club-3090/docs/MULTI_CARD.md).
# Qwen3.6-27B / Qwen3-Next: 80 attn heads, 5 KV heads → TP 1,2,4,5,8,10.
# TP 3/6/7/9 reverse-compute: "number of attention heads must be divisible by
# tensor parallel size" — vLLM errors at boot.
_VALID_TP: dict[str, tuple[int, ...]] = {
    "qwen3_5": (1, 2, 4, 5, 8, 10),
    "qwen3_next": (1, 2, 4, 5, 8, 10),
}


def _valid_tp_values(model: ModelEntry) -> tuple[int, ...] | None:
    return _VALID_TP.get((model.family or "").lower())


def _clamp_tp(tp: int, valid: tuple[int, ...] | None) -> int:
    """Nearest valid TP at-or-below the requested value (per MULTI_CARD.md:
    'use the next-lower valid TP and leave the extras idle')."""
    if valid is None or tp in valid:
        return tp
    lower = [v for v in valid if v <= tp]
    return max(lower) if lower else 1


PRESETS: dict[str, dict[str, Any]] = {
    "general": {
        # Defaults — current behavior.
    },
    "code": {
        # Tuned for IDE coding agents (Cursor / aider / Continue).
        # fp8 KV + tool-call parser already on by default; this preset is mostly
        # a marker for future speculative-decode hooks.
        "extra_args": ["--max-num-seqs", "2"],
    },
    "multi": {
        # Multi-tenant / multi-stream: 4 concurrent sessions, lower per-stream
        # context but full throughput. Mirrors club-3090's dual-turbo.yml.
        "extra_args": ["--max-num-seqs", "4"],
        "max_model_len_cap": 65536,
    },
}


def _apply_preset(name: str | None, overrides: dict[str, Any]) -> dict[str, Any]:
    if not name:
        return overrides
    if name not in PRESETS:
        raise ValueError(f"unknown preset '{name}' (valid: {', '.join(PRESETS)})")
    merged = dict(overrides)
    preset = PRESETS[name]
    pre_extra = list(preset.get("extra_args") or [])
    user_extra = list(merged.get("extra_args") or [])
    if pre_extra:
        merged["extra_args"] = pre_extra + user_extra
    cap = preset.get("max_model_len_cap")
    if cap:
        merged.setdefault("max_model_len_cap", cap)
    return merged


def plan(
    hw: HardwareProfile,
    model: ModelEntry,
    overrides: dict[str, Any] | None = None,
) -> LaunchPlan:
    overrides = overrides or {}
    overrides = _apply_preset(overrides.pop("preset", None), overrides)
    explain: list[str] = []
    warn: list[str] = []
    env: dict[str, str] = {}
    args: list[str] = ["--model", model.local_path or model.repo]

    if "custom_code" in (model.hf_tags or []):
        args += ["--trust-remote-code"]
        explain.append("trust-remote-code (hf tag custom_code)")

    order, pair_size, num_pairs = _nvlink_remap(hw)
    size_gb = float(model.size_gb or 0)
    single_pair_vram_gb = (pair_size * hw.vram_total_per_gpu_gb) if pair_size else 0.0

    tp = overrides.get("tensor_parallel_size")
    pp = overrides.get("pipeline_parallel_size")

    if tp is None and pp is None and order is not None:
        # NVLink topology known. Two regimes:
        #   - large model needing multiple pairs: PP=num_pairs, TP=pair_size
        #   - smaller model fitting in one pair: TP=pair_size, PP=1, expose only the first pair
        # Heuristic threshold: 90% of single-pair VRAM (leaves room for activations+KV).
        if size_gb > 0 and size_gb >= 0.90 * single_pair_vram_gb and num_pairs >= 2:
            tp, pp = pair_size, num_pairs
            env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in order)
            explain.append(
                f"NVLink pairs={num_pairs}x{pair_size}; model {size_gb:.1f}GB ≥ 90% of one pair "
                f"({single_pair_vram_gb:.1f}GB) → PP={pp} TP={tp}, CUDA_VISIBLE_DEVICES={env['CUDA_VISIBLE_DEVICES']}"
            )
        elif size_gb >= 20 or model.quantization in ("awq", "gptq", "fp8"):
            tp, pp = pair_size, 1
            env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in order[:pair_size])
            explain.append(
                f"NVLink pairs available; model {size_gb:.1f}GB fits one pair → TP={tp} PP=1, "
                f"CUDA_VISIBLE_DEVICES={env['CUDA_VISIBLE_DEVICES']}"
            )
        else:
            tp, pp = 1, 1
            explain.append(f"small model {size_gb:.1f}GB → TP=1 PP=1 (one GPU)")

    if tp is None:
        if hw.gpu_count >= 2 and size_gb >= 20:
            tp = hw.gpu_count
        elif hw.gpu_count >= 2 and model.quantization in ("awq", "gptq"):
            tp = hw.gpu_count
        else:
            tp = 1
    if pp is None:
        pp = 1

    valid_tp = _valid_tp_values(model)
    if valid_tp and tp not in valid_tp:
        next_best = _clamp_tp(tp, valid_tp)
        warn.append(
            f"TP={tp} not supported for {model.repo} (family {model.family}; "
            f"valid TP: {', '.join(map(str, valid_tp))}). "
            f"Clamped to TP={next_best} (leave {tp - next_best} card(s) idle)."
        )
        tp = next_best

    args += ["--tensor-parallel-size", str(tp)]
    if pp > 1:
        args += ["--pipeline-parallel-size", str(pp)]
    explain.append(
        f"tp={tp} pp={pp} (GPUs={hw.gpu_count}, model~{model.size_gb or '?'}GB, quant={model.quantization})"
    )

    if model.is_moe:
        if model.num_experts and model.num_experts_per_tok:
            explain.append(
                f"MoE: {model.num_experts} experts x {model.num_experts_per_tok} active/token"
            )
        else:
            explain.append("MoE architecture (expert counts unknown)")

    # PP+TP across the CUDA_VISIBLE_DEVICES remap trips vLLM's custom all-reduce
    # peer-access probe ("Cuda error custom_all_reduce.cuh:455 'invalid argument'").
    # Disable it; NCCL fallback still uses NVLink for TP, no perf loss for PP=2/TP=2.
    if pp > 1 or "CUDA_VISIBLE_DEVICES" in env:
        if not overrides.get("custom_all_reduce", False):
            args += ["--disable-custom-all-reduce"]
            explain.append("disable-custom-all-reduce (NVLink-remap + PP gotcha)")

    # NCCL hint + allocator hint when using multi-GPU NVLink groups.
    if pp > 1 or tp > 1:
        env.setdefault("NCCL_P2P_LEVEL", "NVL")
        env.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

    util = overrides.get("gpu_memory_utilization", _gpu_memory_utilization(hw))
    if pp > 1 and util > GPU_UTIL_PP_CAP:
        # PP-last stage runs sampler over full vocab; headroom required to avoid
        # OOM on first decode batch. Empirical safe ceiling = GPU_UTIL_PP_CAP.
        util = GPU_UTIL_PP_CAP
    args += ["--gpu-memory-utilization", str(util)]
    explain.append(
        f"gpu-memory-utilization={util}"
        f"{' (PP cap)' if pp > 1 and util == GPU_UTIL_PP_CAP else ' (free/total per GPU)'}"
    )

    dtype = overrides.get("dtype", _dtype_for(hw, model))
    if dtype:
        args += ["--dtype", dtype]
        explain.append(f"dtype={dtype}")

    if model.quantization in ("awq", "gptq", "fp8", "bitsandbytes"):
        if model.quantization == "fp8" and hw.is_ampere_or_older:
            warn.append("Model is FP8 but GPUs are CC<8.9 (Ampere). vLLM may refuse to load.")
        emitted_quant = _quantization_arg(hw, model.quantization)
        args += ["--quantization", emitted_quant]
        if emitted_quant != model.quantization:
            explain.append(
                f"quantization={emitted_quant} (mapped from catalog {model.quantization}; "
                f"marlin kernel — bf16-safe + faster)"
            )
        else:
            explain.append(f"quantization={emitted_quant} (from catalog/config)")

    # fp8 KV cache works on Ampere via e5m2 (vLLM picks automatically when
    # --kv-cache-dtype=fp8 on CC<8.9). Frees ~40% of KV pool vs fp16 for the
    # same context budget. Reference: club-3090/docs/DUAL_CARD.md (dual.yml).
    kv_dtype = overrides.get("kv_cache_dtype", "fp8")
    args += ["--kv-cache-dtype", kv_dtype]
    if kv_dtype == "fp8":
        explain.append(
            f"kv-cache-dtype=fp8 ({'e5m2 on Ampere' if hw.is_ampere_or_older else 'e4m3 on Hopper+'})"
        )
    else:
        explain.append(f"kv-cache-dtype={kv_dtype} (override)")

    max_len_override = overrides.get("max_model_len")
    cap = _estimate_kv_cache_budget_tokens(hw, model, gpus=tp * pp)
    model_max = model.context_length
    if max_len_override is not None:
        chosen = max_len_override
    elif model_max and cap:
        chosen = min(model_max, cap)
    elif model_max:
        chosen = model_max
    else:
        chosen = cap or 8192
    preset_cap = overrides.get("max_model_len_cap")
    if preset_cap and chosen > preset_cap:
        chosen = preset_cap
        explain.append(f"max-model-len capped at {preset_cap} by preset")
    args += ["--max-model-len", str(chosen)]
    explain.append(f"max-model-len={chosen} (model={model_max}, KV-budget={cap})")

    parser = overrides.get("tool_call_parser", _tool_call_parser_for(model))
    if overrides.get("disable_tool_calls"):
        parser = None
    if parser:
        args += ["--enable-auto-tool-choice", "--tool-call-parser", parser]
        explain.append(f"tool-call-parser={parser} (auto)")

    reasoning = overrides.get("reasoning_parser", _reasoning_parser_for(model))
    if overrides.get("disable_reasoning_parser"):
        reasoning = None
    if reasoning:
        args += ["--reasoning-parser", reasoning]
        explain.append(f"reasoning-parser={reasoning} (thinking split out of content)")

    args += ["--host", overrides.get("host", BIND_HOST)]
    args += ["--port", str(overrides.get("port", SERVE_PORT))]
    args += ["--served-model-name", overrides.get("served_model_name", model.repo)]
    args += ["--no-enable-log-requests"]

    api_key = overrides.get("api_key")
    if api_key:
        env["VLLM_API_KEY"] = api_key  # vLLM reads this; keeps the key out of the process list

    max_num_seqs = overrides.get("max_num_seqs")
    if max_num_seqs is None and pp > 1:
        # Gotcha: PP-last stage runs sampler over full vocab; default 256 OOMs at
        # gpu_mem_util≥0.88 on 24 GB GPUs. Cap to 32 — KV concurrency is fine.
        max_num_seqs = 32
        explain.append("max-num-seqs=32 (PP sampler-OOM cap)")
    if max_num_seqs is not None and not any(a == "--max-num-seqs" for a in args):
        args += ["--max-num-seqs", str(max_num_seqs)]

    extra = overrides.get("extra_args") or []
    args += list(extra)

    total_vram = hw.vram_total_aggregate_gb
    if model.quantization is None and (model.size_gb or 0) > 0.95 * total_vram:
        warn.append(
            f"Unquantized model {model.size_gb:.0f} GB > 95% of total VRAM ({total_vram:.0f} GB). "
            "Consider an AWQ/GPTQ variant."
        )
    if tp > 1 and not hw.has_nvlink:
        warn.append("Tensor parallel >1 without NVLink — PCIe latency will hurt throughput.")

    return LaunchPlan(args=args, env=env, explanation=explain, warnings=warn)


_LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")


def plan_llama_cpp(
    hw: HardwareProfile,
    model: ModelEntry,
    gguf_path: Path,
    overrides: dict[str, Any] | None = None,
) -> LaunchPlan:
    """Plan a llama.cpp launch and add the API key every route needs.

    The per-profile planners below never read `api_key`, so the key is applied
    here, once, to all of them. A server that listens beyond loopback without
    a key is refused.
    """
    launch = _plan_llama_cpp(hw, model, gguf_path, overrides)
    key = (overrides or {}).get("api_key")
    host = (overrides or {}).get("host", BIND_HOST)
    if key and launch.binary:
        launch.env["LLAMA_API_KEY"] = key  # llama-server reads this; keeps the key out of the process list
    elif key:
        launch.args += ["--api_key", key]  # llama-cpp-python has no such variable
    elif host not in _LOOPBACK_HOSTS:
        raise ValueError(
            f"refusing to serve llama.cpp on {host} without an api key; "
            "pass an api key or set host to 127.0.0.1"
        )
    return launch


def _plan_llama_cpp(
    hw: HardwareProfile,
    model: ModelEntry,
    gguf_path: Path,
    overrides: dict[str, Any] | None = None,
) -> LaunchPlan:
    """Launch-arg generator for the llama.cpp engine (llama-cpp-python or the
    native llama-server binary). No NVLink remap, no CUDA_VISIBLE_DEVICES —
    llama.cpp layer-splits GPUs itself.

    Context budget: llama.cpp default KV cache is fp16 (~2048 tokens/GB), so
    the shared fp8-oriented budget is halved — except for the tq3 profile,
    whose compressed KV (q4_0/tq3_0) keeps the full budget.
    """
    overrides = overrides or {}
    explain: list[str] = []
    warn: list[str] = []

    runtime = overrides.get("runtime") or model.runtime or "python"
    profile = overrides.get("launch_profile") or model.launch_profile
    if runtime not in ("python", "native"):
        raise ValueError(f"unknown llama.cpp runtime '{runtime}' (valid: python, native)")
    if profile not in (None, "tq3", "laguna", "ornith", "euryale"):
        raise ValueError(
            f"unknown llama.cpp launch profile '{profile}' (valid: tq3, laguna, ornith, euryale)"
        )

    args: list[str] = ["--model", str(gguf_path)]

    total_vram = hw.vram_total_aggregate_gb
    size_gb = float(model.size_gb or 0)
    if size_gb > 0.95 * total_vram:
        warn.append(
            f"Model {size_gb:.0f} GB > 95% of total VRAM ({total_vram:.0f} GB); "
            "partial CPU offload may happen. Fit guard: keeping full GPU layers."
        )

    binary = overrides.get("binary") or model.binary
    if binary and runtime != "native":
        raise ValueError(
            f"per-entry binary ({binary}) requires runtime 'native' — "
            "python runtime uses llama-cpp-python instead"
        )

    if profile == "tq3":
        explain.append("launch_profile=tq3 (TQ3_4S quant; TurboQuant fork required)")
        if runtime != "native":
            raise ValueError(
                "launch_profile 'tq3' requires runtime 'native' — TQ3_4S tensors "
                "load only in the turbo-tan/llama.cpp-tq3 fork binary"
            )
        args += [
            "--host", overrides.get("host", BIND_HOST),
            "--port", str(overrides.get("port", SERVE_PORT)),
            "-c", str(overrides.get("ctx", 32768)),
            "-np", "1",
            "-ngl", "999",
            "--n-cpu-moe", "0",
            "-fa", "on",
            "-ctk", "q4_0",
            "-ctv", "tq3_0",
            "--reasoning", "on",
            # A budget here is a hard guillotine, not a nudge: llama.cpp stops
            # emitting reasoning at the cap, and a model mid-deliberation
            # carries on thinking into `content` — measured as a five-finding
            # list restated 95 times. -1 (unlimited) is the honest default;
            # cap it per-launch with `--reasoning-budget` when you want one.
            "--reasoning-budget", str(overrides.get("reasoning_budget", -1)),
            "--reasoning-format", "deepseek",
            "--jinja",
            "-t", "16", "-tb", "16",
            "-b", "8192",
            "--fit", "on",
            "--metrics",
        ]
        explain.append("full-GPU offload (-ngl 999, no CPU MoE) + compressed KV (q4_0/tq3_0)")
        return LaunchPlan(args=args, env={}, binary=binary, explanation=explain, warnings=warn)

    if profile == "laguna":
        explain.append("launch_profile=laguna (Laguna arch; needs llama.cpp b10087+ or poolside laguna fork)")
        if runtime != "native":
            raise ValueError(
                "launch_profile 'laguna' requires runtime 'native' — "
                "llama-cpp-python is too old for the laguna arch"
            )
        args += [
            "--host", overrides.get("host", BIND_HOST),
            "--port", str(overrides.get("port", SERVE_PORT)),
            "-c", str(overrides.get("ctx", 16384)),
            "-np", "1",
            "-ngl", "999",
            "--n-cpu-moe", "0",
            "-fa", "on",
            "-ctk", "q4_0",
            "-ctv", "q4_0",
            "--jinja",
            "-t", "16", "-tb", "16",
            "-b", "8192",
            "--fit", "on",
            "--metrics",
        ]
        explain.append("full-GPU offload (-ngl 999, no CPU MoE) + compressed KV (q4_0) + flash attention")
        return LaunchPlan(args=args, env={}, binary=binary, explanation=explain, warnings=warn)

    if profile == "ornith":
        explain.append("launch_profile=ornith (Qwen3.5-MoE arch; mainline llama.cpp b10437+)")
        if runtime != "native":
            raise ValueError(
                "launch_profile 'ornith' requires runtime 'native' — the qwen35moe "
                "arch needs a mainline llama-server binary, not llama-cpp-python"
            )
        args += [
            "--host", overrides.get("host", BIND_HOST),
            "--port", str(overrides.get("port", SERVE_PORT)),
            "-c", str(overrides.get("ctx", 16384)),
            "-np", "1",
            "-ngl", "999",
            "--n-cpu-moe", "0",
            "-fa", "on",
            "-ctk", "q4_0",
            "-ctv", "q4_0",
            # Ornith reasons by default. Without an explicit split the <think>
            # block lands in `content` and pollutes the answer, so separate it
            # and leave the budget unlimited (see the tq3 note above).
            "--reasoning", "on",
            "--reasoning-budget", str(overrides.get("reasoning_budget", -1)),
            "--reasoning-format", "deepseek",
            "--jinja",
            "-t", "16", "-tb", "16",
            "-b", "8192",
            "--fit", "on",
            "--metrics",
        ]
        explain.append("full-GPU offload (-ngl 999, no CPU MoE) + compressed KV (q4_0) + reasoning split")
        return LaunchPlan(args=args, env={}, binary=binary, explanation=explain, warnings=warn)

    if profile == "euryale":
        explain.append("launch_profile=euryale (dense Llama-3.3 GGUF; mainline llama.cpp)")
        if runtime != "native":
            raise ValueError(
                "launch_profile 'euryale' requires runtime 'native' — the generic "
                "python path passes --n_ctx, which llama-server does not accept"
            )
        args += [
            "--host", overrides.get("host", BIND_HOST),
            "--port", str(overrides.get("port", SERVE_PORT)),
            "-c", str(overrides.get("ctx", 24576)),
            "-np", "1",
            "-ngl", "999",
            "--split-mode", "layer",
            "-fa", "on",
            # Dense 70B at Q6_K leaves ~40 GB spare across the four cards, so
            # the KV stays at q8_0 — q4_0 buys context this model never needs
            # and costs recall inside a long roleplay scene.
            "-ctk", "q8_0",
            "-ctv", "q8_0",
            "--jinja",
            "-t", "16", "-tb", "16",
            "-b", "8192",
            "--fit", "on",
            "--metrics",
        ]
        explain.append("full-GPU layer split (-ngl 999) + q8_0 KV + flash attention; no reasoning split (dense chat model)")
        return LaunchPlan(args=args, env={}, binary=binary, explanation=explain, warnings=warn)

    cap = _estimate_kv_cache_budget_tokens(hw, model)
    ctx = overrides.get("ctx")
    if ctx is None:
        kv_ctx = (cap // 2) if runtime == "python" else cap
        model_max = model.context_length
        chosen = min(model_max, kv_ctx) if model_max else kv_ctx
        ctx = max(4096, chosen)
        explain.append(
            f"ctx={ctx} (KV budget {kv_ctx}{' — halved for fp16 KV' if runtime == 'python' else ''})"
        )
    else:
        ctx = int(ctx)

    args += ["--host", overrides.get("host", BIND_HOST)]
    args += ["--port", str(overrides.get("port", SERVE_PORT))]
    args += ["--n_ctx", str(ctx)]

    if runtime == "native":
        args += ["-ngl", "999", "--metrics", "-t", "16", "-tb", "16"]
        explain.append("native llama-server (-ngl 999, --metrics, 16 threads)")
    else:
        layers = overrides.get("n_gpu_layers", 99)
        args += ["--n_gpu_layers", str(layers)]
        if hw.gpu_count > 1:
            split = overrides.get("tensor_split")
            if split is None:
                split = ",".join(["0.25"] * hw.gpu_count)
            args += ["--tensor_split", str(split)]
            explain.append(f"tensor_split={split} across {hw.gpu_count} GPUs")
        explain.append("llama-cpp-python server")

    return LaunchPlan(args=args, env={}, binary=binary, explanation=explain, warnings=warn)
def ask_claude_prompt(hw: HardwareProfile, model: ModelEntry) -> str:
    """Return a copy-pasteable prompt for an external Claude session when
    autoconfig can't make a confident call. The user runs this manually.
    """
    return (
        "I need vLLM launch flags for the following setup.\n\n"
        f"GPUs: {hw.gpu_count}x {hw.gpus[0].name if hw.gpus else 'unknown'}, "
        f"VRAM per GPU: {hw.vram_total_per_gpu_gb:.1f} GB, "
        f"NVLink: {hw.has_nvlink}, "
        f"CC: {hw.gpus[0].compute_capability if hw.gpus else 'unknown'}\n"
        f"Model: {model.repo}\n"
        f"  size_gb: {model.size_gb}\n"
        f"  family: {model.family}\n"
        f"  quantization: {model.quantization}\n"
        f"  dtype: {model.dtype}\n"
        f"  context_length: {model.context_length}\n\n"
        "Output ONLY the CLI args after `python -m vllm.entrypoints.openai.api_server`, "
        "one per line, no commentary."
    )
