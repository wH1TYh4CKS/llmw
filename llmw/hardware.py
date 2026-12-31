"""Hardware profiler — GPU/CPU/RAM/NVLink detection via pynvml + psutil.

HardwareProfile is the single source of truth handed to autoconfig. No torch.
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from typing import Any

try:
    import pynvml  # nvidia-ml-py
except ImportError:  # pragma: no cover
    pynvml = None  # type: ignore[assignment]


@dataclass
class GPUInfo:
    index: int
    name: str
    uuid: str
    vram_total_gb: float
    vram_free_gb: float
    compute_capability: tuple[int, int]
    nvlink_peers: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["compute_capability"] = list(self.compute_capability)
        return d


@dataclass
class HardwareProfile:
    gpus: list[GPUInfo]
    driver_version: str
    cuda_runtime: str
    cpu_cores: int
    ram_total_gb: float
    ram_free_gb: float

    @property
    def gpu_count(self) -> int:
        return len(self.gpus)

    @property
    def vram_total_per_gpu_gb(self) -> float:
        return min(g.vram_total_gb for g in self.gpus) if self.gpus else 0.0

    @property
    def vram_free_per_gpu_gb(self) -> float:
        return min(g.vram_free_gb for g in self.gpus) if self.gpus else 0.0

    @property
    def vram_total_aggregate_gb(self) -> float:
        return sum(g.vram_total_gb for g in self.gpus)

    @property
    def has_nvlink(self) -> bool:
        return any(g.nvlink_peers for g in self.gpus)

    @property
    def is_ampere_or_older(self) -> bool:
        return all(g.compute_capability < (8, 9) for g in self.gpus) if self.gpus else True

    def to_dict(self) -> dict[str, Any]:
        return {
            "gpus": [g.to_dict() for g in self.gpus],
            "driver_version": self.driver_version,
            "cuda_runtime": self.cuda_runtime,
            "cpu_cores": self.cpu_cores,
            "ram_total_gb": self.ram_total_gb,
            "ram_free_gb": self.ram_free_gb,
            "gpu_count": self.gpu_count,
            "has_nvlink": self.has_nvlink,
        }


def _ram_gb() -> tuple[float, float]:
    try:
        import psutil
        vm = psutil.virtual_memory()
        return vm.total / 1024**3, vm.available / 1024**3
    except ImportError:
        with open("/proc/meminfo") as f:
            meminfo = {k: v for k, v in (line.split(":", 1) for line in f)}
        kb_total = int(meminfo["MemTotal"].strip().split()[0])
        kb_free = int(meminfo["MemAvailable"].strip().split()[0])
        return kb_total / 1024**2, kb_free / 1024**2


def snapshot() -> dict[str, Any]:
    """Live per-GPU metrics: util %, temp, power, VRAM used, clocks, fan.

    Distinct from detect() — meant to be called every 1-2s for the monitor
    view. Each call does a fresh nvmlInit/Shutdown so it stays cheap.
    """
    import time
    if pynvml is None:
        return {"gpus": [], "ts": time.time(), "error": "pynvml missing"}
    try:
        pynvml.nvmlInit()
    except pynvml.NVMLError as exc:  # no libnvidia-ml, or no driver behind it
        return {"gpus": [], "ts": time.time(), "error": str(exc)}
    try:
        out: list[dict[str, Any]] = []
        try:
            count = pynvml.nvmlDeviceGetCount()
        except pynvml.NVMLError as exc:
            return {"gpus": [], "ts": time.time(), "error": str(exc)}
        for i in range(count):
            try:
                h = pynvml.nvmlDeviceGetHandleByIndex(i)
            except pynvml.NVMLError as exc:
                out.append({
                    "index": i, "name": "UNREACHABLE",
                    "error": str(exc),
                    "gpu_util_pct": None, "mem_util_pct": None,
                    "vram_used_gb": None, "vram_total_gb": None,
                    "temp_c": None, "power_w": None, "power_limit_w": None,
                    "fan_pct": None, "sm_mhz": None, "mem_mhz": None,
                    "procs": [],
                })
                continue
            name = pynvml.nvmlDeviceGetName(h)
            if isinstance(name, bytes):
                name = name.decode()
            util = pynvml.nvmlDeviceGetUtilizationRates(h)
            mem = pynvml.nvmlDeviceGetMemoryInfo(h)
            temp = pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)
            power_w: float | None = None
            power_limit_w: float | None = None
            try:
                power_w = pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0
                power_limit_w = pynvml.nvmlDeviceGetEnforcedPowerLimit(h) / 1000.0
            except pynvml.NVMLError:
                pass
            fan: int | None = None
            try:
                fan = pynvml.nvmlDeviceGetFanSpeed(h)
            except pynvml.NVMLError:
                pass
            sm_mhz: int | None = None
            mem_mhz: int | None = None
            try:
                sm_mhz = pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM)
                mem_mhz = pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_MEM)
            except pynvml.NVMLError:
                pass
            procs: list[dict[str, Any]] = []
            try:
                for p in pynvml.nvmlDeviceGetComputeRunningProcesses(h):
                    procs.append({
                        "pid": p.pid,
                        "vram_mb": (p.usedGpuMemory or 0) / 1024**2,
                    })
            except pynvml.NVMLError:
                pass
            out.append({
                "index": i,
                "name": name,
                "gpu_util_pct": util.gpu,
                "mem_util_pct": util.memory,
                "vram_used_gb": round(mem.used / 1024**3, 2),
                "vram_total_gb": round(mem.total / 1024**3, 2),
                "temp_c": temp,
                "power_w": round(power_w, 1) if power_w is not None else None,
                "power_limit_w": round(power_limit_w, 0) if power_limit_w is not None else None,
                "fan_pct": fan,
                "sm_mhz": sm_mhz,
                "mem_mhz": mem_mhz,
                "procs": procs,
            })
        return {"gpus": out, "ts": time.time()}
    finally:
        pynvml.nvmlShutdown()


NO_CARD = "No NVIDIA card was found"


class NoCard(RuntimeError):
    """No usable NVIDIA card; the text is the one line the user sees."""


def require(need_card: bool = False) -> HardwareProfile:
    """detect() with a failure as NoCard; `need_card` refuses zero cards too."""
    try:
        hw = detect()
    except Exception as exc:  # as broad as doctor's GPU check
        raise NoCard(f"No NVIDIA card can be read: {exc}") from exc
    if need_card and not hw.gpus:
        raise NoCard(NO_CARD)
    return hw


def detect() -> HardwareProfile:
    if pynvml is None:
        raise RuntimeError("pynvml not installed; cannot enumerate GPUs")
    pynvml.nvmlInit()
    try:
        gpus: list[GPUInfo] = []
        count = pynvml.nvmlDeviceGetCount()
        for i in range(count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode()
            uuid = pynvml.nvmlDeviceGetUUID(handle)
            if isinstance(uuid, bytes):
                uuid = uuid.decode()
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            major, minor = pynvml.nvmlDeviceGetCudaComputeCapability(handle)
            peers: list[int] = []
            for link in range(pynvml.NVML_NVLINK_MAX_LINKS):
                try:
                    state = pynvml.nvmlDeviceGetNvLinkState(handle, link)
                    if state == pynvml.NVML_FEATURE_ENABLED:
                        remote = pynvml.nvmlDeviceGetNvLinkRemotePciInfo(handle, link)
                        for j in range(count):
                            if j == i:
                                continue
                            other = pynvml.nvmlDeviceGetHandleByIndex(j)
                            other_pci = pynvml.nvmlDeviceGetPciInfo(other)
                            if other_pci.busId == remote.busId and j not in peers:
                                peers.append(j)
                except pynvml.NVMLError:
                    continue
            gpus.append(GPUInfo(
                index=i, name=name, uuid=uuid,
                vram_total_gb=mem.total / 1024**3,
                vram_free_gb=mem.free / 1024**3,
                compute_capability=(major, minor),
                nvlink_peers=sorted(peers),
            ))
        driver = pynvml.nvmlSystemGetDriverVersion()
        if isinstance(driver, bytes):
            driver = driver.decode()
        try:
            cuda_int = pynvml.nvmlSystemGetCudaDriverVersion()
            cuda = f"{cuda_int // 1000}.{(cuda_int % 1000) // 10}"
        except Exception:
            cuda = "unknown"
        ram_total, ram_free = _ram_gb()
        return HardwareProfile(
            gpus=gpus,
            driver_version=driver,
            cuda_runtime=cuda,
            cpu_cores=os.cpu_count() or 1,
            ram_total_gb=ram_total,
            ram_free_gb=ram_free,
        )
    finally:
        pynvml.nvmlShutdown()
