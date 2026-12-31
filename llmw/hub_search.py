"""Hugging Face Hub model search with size/MoE/fit awareness.

Fit logic: total VRAM across all GPUs, reserve 15% for KV cache + activations.
NVLink + tensor-parallel means weights pool across GPUs, so we use total VRAM.
"""
from __future__ import annotations

import re
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import requests
from huggingface_hub import HfApi
from huggingface_hub.utils import HfHubHTTPError

from llmw.config import FIT_VRAM_FRACTION
from llmw.tokens import get_hf_token

HF_API = "https://huggingface.co/api/models"

QUANT_TAGS = {
    "nvfp4": ("nvfp4",),
    "mxfp4": ("mxfp4",),
    "fp4": ("fp4", "4bit-fp4"),
    "awq": ("awq", "4bit-awq"),
    "gptq": ("gptq", "4bit-gptq"),
    "autoround": ("autoround", "auto-round", "intel-autoround"),
    "fp8": ("fp8",),
    "int4": ("int4", "4-bit", "4bit"),
    "int8": ("int8", "8-bit", "8bit"),
    "bnb": ("bitsandbytes", "bnb"),
    "gguf": ("gguf",),
}

# Fallback: scan repo name when tags don't expose the format.
NAME_FORMAT_RE = [
    (re.compile(r"NVFP4", re.I), "nvfp4"),
    (re.compile(r"MXFP4", re.I), "mxfp4"),
    (re.compile(r"FP4", re.I), "fp4"),
    (re.compile(r"AutoRound", re.I), "autoround"),
    (re.compile(r"FP8", re.I), "fp8"),
    (re.compile(r"AWQ", re.I), "awq"),
    (re.compile(r"GPTQ", re.I), "gptq"),
    (re.compile(r"INT4", re.I), "int4"),
    (re.compile(r"INT8", re.I), "int8"),
    (re.compile(r"GGUF", re.I), "gguf"),
]

# Minimum NVIDIA compute capability needed for vLLM to run each format.
# Reference: vLLM kernel docs + NVIDIA tensor-core matrix.
#   Blackwell (RTX 50xx, B100/B200) = CC 10.0 → FP4 family
#   Hopper (H100) / Ada (RTX 40xx)   = CC 8.9  → native FP8
#   Ampere (RTX 30xx, A100)          = CC 8.0–8.6 → AWQ/GPTQ/INT4/INT8/BF16
#   Turing (RTX 20xx)                = CC 7.5  → INT8/INT4 (AWQ/GPTQ marlin)
QUANT_MIN_CC: dict[str, tuple[int, int]] = {
    "nvfp4": (10, 0),
    "mxfp4": (10, 0),
    "fp4":   (10, 0),
    "fp8":   (8, 9),
    "awq":   (7, 5),
    "gptq":  (7, 5),
    "autoround": (7, 5),
    "int4":  (7, 5),
    "int8":  (7, 5),
    "bnb":   (7, 5),
    "fp16":  (7, 0),
}

# Exotic / non-vLLM formats (still listed for context, but always compat=False).
NON_VLLM_FORMATS = {"gguf", "dflash", "eagle", "mlx", "exl2"}
NON_VLLM_NAME_RE = re.compile(r"(DFlash|EAGLE|MLX|EXL2)", re.I)

MOE_TAG_HINTS = ("moe", "mixture-of-experts", "mixtral", "deepseekmoe", "qwen3-moe")
MOE_NAME_RE = re.compile(r"(?:^|[-_/])(A\d+B|moe|mixtral|mixture)", re.IGNORECASE)

WEIGHT_EXTS = (".safetensors", ".bin", ".pt")


def _classify_quant(repo: str, tags: Iterable[str]) -> str:
    # Repo-name format markers take precedence — uploaders put the actual
    # weight format in the name (NVFP4, AWQ, GPTQ) while tags are often noisy
    # (e.g. "8-bit" from an MTP draft model on an NVFP4 main weight).
    for rx, label in NAME_FORMAT_RE:
        if rx.search(repo):
            return label
    t = {x.lower() for x in tags}
    for label, needles in QUANT_TAGS.items():
        if any(n in t for n in needles):
            return label
    return "fp16"


def _is_exotic(repo: str) -> bool:
    return bool(NON_VLLM_NAME_RE.search(repo))


def _hw_min_cc(hw: dict[str, Any]) -> tuple[int, int] | None:
    if not hw:
        return None
    ccs = [tuple(g.get("compute_capability") or []) for g in hw.get("gpus", [])]
    ccs = [c for c in ccs if len(c) == 2]
    if not ccs:
        return None
    return min(ccs)


def _is_compatible(quant: str, repo: str, hw_cc: tuple[int, int] | None) -> bool | None:
    if quant in NON_VLLM_FORMATS:
        return False
    if _is_exotic(repo):
        return False
    if hw_cc is None:
        return None
    needed = QUANT_MIN_CC.get(quant)
    if needed is None:
        return None
    return hw_cc >= needed


def _why_incompatible(quant: str, repo: str, hw_cc: tuple[int, int] | None) -> str:
    if quant in NON_VLLM_FORMATS:
        return f"{quant.upper()} not supported by vLLM"
    if _is_exotic(repo):
        m = NON_VLLM_NAME_RE.search(repo)
        return f"{m.group(0)} not supported by vLLM"
    needed = QUANT_MIN_CC.get(quant)
    if needed and hw_cc and hw_cc < needed:
        return f"{quant.upper()} needs CC {needed[0]}.{needed[1]}+, you have CC {hw_cc[0]}.{hw_cc[1]}"
    return "unknown"


def _is_gguf_only(tags: Iterable[str]) -> bool:
    t = {x.lower() for x in tags}
    return "gguf" in t and not any(n in t for n in ("safetensors", "awq", "gptq", "fp8"))


def _detect_moe(repo: str, tags: Iterable[str]) -> bool:
    t = {x.lower() for x in tags}
    if any(h in t for h in MOE_TAG_HINTS):
        return True
    return bool(MOE_NAME_RE.search(repo))


def _size_gb(repo: str, api: HfApi, token: str | None) -> float | None:
    try:
        info = api.model_info(repo, files_metadata=True, token=token)
    except HfHubHTTPError:
        return None
    total = 0
    has_safetensors = False
    for s in info.siblings or []:
        name = (s.rfilename or "").lower()
        size = s.size or 0
        if name.endswith(".safetensors"):
            has_safetensors = True
            total += size
        elif name.endswith(WEIGHT_EXTS) and not has_safetensors:
            total += size
    if total == 0:
        return None
    return round(total / (1024 ** 3), 2)


def _fit_budget_gb(hw: dict[str, Any]) -> float:
    vram = sum((g.get("vram_total_gb") or 0) for g in hw.get("gpus", []))
    return vram * FIT_VRAM_FRACTION


def search(
    query: str,
    limit: int = 20,
    sort: str = "downloads",
    quant: str | None = None,
    include_gguf: bool = False,
    text_generation_only: bool = True,
    enrich: bool = True,
    fit_only: bool = False,
    hw: dict[str, Any] | None = None,
    include_incompatible: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Search HF Hub, enrich with size + MoE + fit annotations.

    enrich=True fetches per-model metadata for accurate sizes (parallelized).
    fit_only=True requires hw + filters to repos whose weights fit under budget.
    """
    params = {
        "search": query,
        "limit": max(1, min(limit * 3, 100)),
        "sort": sort,
        "direction": "-1",
        "full": "false",
    }
    tok = get_hf_token()
    headers: dict[str, str] = {"Authorization": f"Bearer {tok}"} if tok else {}
    r = requests.get(HF_API, params=params, headers=headers, timeout=20)
    r.raise_for_status()
    raw = r.json()

    hw_cc = _hw_min_cc(hw) if hw else None

    candidates: list[dict[str, Any]] = []
    drop_reasons: dict[str, int] = {}
    for m in raw:
        tags = m.get("tags") or []
        pipeline = m.get("pipeline_tag")
        if text_generation_only and pipeline and pipeline != "text-generation":
            continue
        if not include_gguf and _is_gguf_only(tags):
            continue
        repo = m.get("id") or m.get("modelId")
        q = _classify_quant(repo, tags)
        if quant and q != quant.lower():
            continue
        compat = _is_compatible(q, repo, hw_cc)
        if not include_incompatible and compat is False:
            reason = _why_incompatible(q, repo, hw_cc)
            drop_reasons[reason] = drop_reasons.get(reason, 0) + 1
            continue
        candidates.append({
            "repo": repo,
            "downloads": m.get("downloads") or 0,
            "quant": q,
            "moe": _detect_moe(repo, tags),
            "compat": compat,
            "compat_reason": None if compat is not False else _why_incompatible(q, repo, hw_cc),
            "pipeline_tag": pipeline,
            "gated": bool(m.get("gated")),
            "lastModified": m.get("lastModified"),
            "tags": tags,
        })
        if len(candidates) >= limit * 2:
            break

    if enrich and candidates:
        api = HfApi()
        with ThreadPoolExecutor(max_workers=8) as ex:
            future_map = {ex.submit(_size_gb, c["repo"], api, tok): c for c in candidates}
            for fut in as_completed(future_map):
                future_map[fut]["size_gb"] = fut.result()
    else:
        for c in candidates:
            c["size_gb"] = None

    budget = _fit_budget_gb(hw) if hw else None
    for c in candidates:
        if budget is None or c["size_gb"] is None:
            c["fits"] = None
        else:
            c["fits"] = c["size_gb"] <= budget

    if fit_only:
        candidates = [c for c in candidates if c["fits"] is True]

    meta = {
        "filtered_incompatible": drop_reasons,
        "hw_cc": list(hw_cc) if hw_cc else None,
        "include_incompatible": include_incompatible,
    }
    return candidates[:limit], meta
