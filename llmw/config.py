"""Static config + path resolver. Env vars override defaults; no config file in v1."""
from __future__ import annotations

import os
from pathlib import Path


def _env_path(name: str, default: Path) -> Path:
    return Path(os.environ.get(name, str(default))).expanduser().resolve()


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return int(raw) if raw else default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    return float(raw) if raw else default


def _env_str(name: str, default: str) -> str:
    return os.environ.get(name, default)


ROOT: Path = _env_path("LLMW_ROOT", Path(__file__).resolve().parent.parent)
DATA_DIR: Path = _env_path("LLMW_DATA", ROOT / "data")
MODELS_DIR: Path = _env_path("LLMW_MODELS", DATA_DIR / "models")
LOG_DIR: Path = _env_path("LLMW_LOGS", DATA_DIR / "logs")
RUN_DIR: Path = _env_path("LLMW_RUN", DATA_DIR / "run")
CATALOG_PATH: Path = DATA_DIR / "catalog.json"
API_TOKEN_PATH: Path = DATA_DIR / "api_token"
HF_TOKEN_PATH: Path = Path.home() / ".llm_manager_hf_token"
PID_FILE: Path = RUN_DIR / "daemon.pid"
SERVE_PID_FILE: Path = RUN_DIR / "serve.pid"
ACTIVE_FILE: Path = RUN_DIR / "active.json"

# Engine-shared serve port. LLMW_VLLM_PORT kept as the env name for back-compat.
BIND_HOST: str = _env_str("LLMW_HOST", "0.0.0.0")
SERVE_PORT: int = _env_int("LLMW_VLLM_PORT", 8000)
ADMIN_PORT: int = _env_int("LLMW_ADMIN_PORT", 8001)
ADVERTISED_HOST: str = _env_str("LLMW_ADVERTISED", "192.168.1.10")

# Deprecated aliases — callers should use the SERVE_* names.
VLLM_PID_FILE: Path = SERVE_PID_FILE
VLLM_PORT: int = SERVE_PORT

def _env_labels(name: str, default: dict[int, str]) -> dict[int, str]:
    """`LLMW_GPU_LABELS="0=ROG PCIe1,1=Zotac M.2"` — physical-slot names by NVML
    index. Rig-specific, so it must be overridable rather than compiled in."""
    raw = os.environ.get(name)
    if not raw:
        return dict(default)
    labels: dict[int, str] = {}
    for pair in raw.split(","):
        index, _, label = pair.partition("=")
        try:
            labels[int(index.strip())] = label.strip()
        except ValueError:
            continue
    return labels or dict(default)


# Physical-card labels by NVML/nvidia-smi index (PCI bus order, stable).
# Verified 2026-05-27 via dmidecode slot table + lspci SVendor:
#   0 = ASUS ROG Strix @ PCIEX16(G5)_1   (bus 01)
#   1 = ZOTAC          @ M.2_1(Socket3)  (bus 02)
#   2 = ASUS ROG Strix @ PCIEX16(G5)_2   (bus 03)
#   3 = ZOTAC          @ PCIEX16(G4)     (bus 09)
GPU_LABELS: dict[int, str] = _env_labels("LLMW_GPU_LABELS", {
    0: "ROG PCIe1",
    1: "Zotac M.2",
    2: "ROG PCIe2",
    3: "Zotac PCIe3",
})

VRAM_HEADROOM_GB: float = _env_float("LLMW_VRAM_HEADROOM", 0.6)
GPU_UTIL_MIN: float = _env_float("LLMW_GPU_UTIL_MIN", 0.90)
GPU_UTIL_MAX: float = _env_float("LLMW_GPU_UTIL_MAX", 0.96)
GPU_UTIL_PP_CAP: float = _env_float("LLMW_GPU_UTIL_PP_CAP", 0.92)
FIT_VRAM_FRACTION: float = _env_float("LLMW_FIT_VRAM_FRACTION", 0.94)


def ensure_dirs() -> None:
    for d in (DATA_DIR, MODELS_DIR, LOG_DIR, RUN_DIR):
        d.mkdir(parents=True, exist_ok=True)
