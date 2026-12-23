"""Print the launch plan llmw would choose, on a simulated 4x RTX 3090 box.

Needs no GPU, no model files and no network:  python tools/plan_demo.py [size_gb]
The four cards are 24 GB each, joined in NVLink pairs (0,2) and (1,3).
"""
from __future__ import annotations

import json
import sys

from llmw import autoconfig
from llmw.catalog import ModelEntry
from llmw.hardware import GPUInfo, HardwareProfile


def simulated_box() -> HardwareProfile:
    peers = {0: [2], 1: [3], 2: [0], 3: [1]}
    gpus = [
        GPUInfo(i, "NVIDIA GeForce RTX 3090", f"GPU-sim-{i}", 24.0, 23.4, (8, 6), peers[i])
        for i in range(4)
    ]
    return HardwareProfile(gpus, "580.00", "12.9", 32, 128.0, 100.0)


def main() -> int:
    size = float(sys.argv[1]) if len(sys.argv) > 1 else 29.0
    model = ModelEntry(
        repo="example/model-awq", quantization="awq", dtype="bfloat16",
        context_length=131072, size_gb=size, local_path="/models/example",
    )
    launch = autoconfig.plan(simulated_box(), model)
    print(json.dumps(launch.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
