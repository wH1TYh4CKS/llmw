"""llama.cpp serving backend — python runtime (llama-cpp-python) or native
`llama-server` binary (required for TQ3_4S-quantized models like
R2-DeepSeek-V4-Flash; stock llama-cpp-python cannot load that tensor type).
"""
from __future__ import annotations

import os
import sys
from typing import Any

import requests

from llmw.backends.base import ActiveState, SubprocessBackend

LLAMA_CPP_MODULE = "llama_cpp.server"
DEFAULT_NATIVE_BINARY = os.environ.get(
    "LLMW_LLAMA_BINARY",
    str(os.path.expanduser("~/llama.cpp/build/bin/llama-server")),
)


class LlamaCppBackend(SubprocessBackend):
    engine = "llama-cpp"

    def __init__(self, runtime: str = "python") -> None:
        super().__init__()
        if runtime not in ("python", "native"):
            raise ValueError(f"unknown llama.cpp runtime '{runtime}' (valid: python, native)")
        self.runtime = runtime

    def build_command(self, args: list[str], binary: str | None = None) -> list[str]:
        if self.runtime == "native":
            chosen = binary or os.environ.get("LLMW_LLAMA_BINARY") or DEFAULT_NATIVE_BINARY
            if not os.path.isfile(chosen):
                raise RuntimeError(
                    f"llama-server binary not found: {chosen} — set LLMW_LLAMA_BINARY"
                    f" or a catalog binary field"
                )
            return [chosen, *args]
        return [sys.executable, "-m", LLAMA_CPP_MODULE, *args]

    def parse_metrics(self, state: ActiveState) -> dict[str, Any]:
        """llama.cpp has no vLLM-style rich metrics. Scrape a native
        llama-server /metrics endpoint when present (started with --metrics);
        otherwise report running + error only — no fabricated stat fields."""
        base: dict[str, Any] = {"available": True, "engine": self.engine, "running": True}
        try:
            r = requests.get(f"http://127.0.0.1:{state.port}/metrics", timeout=3)
        except requests.RequestException as exc:
            base["error"] = str(exc)
            return base
        if r.status_code != 200 or "text/plain" not in (r.headers.get("content-type") or ""):
            return base
        scalars: dict[str, float] = {}
        for line in r.text.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                name, val = line.rsplit(maxsplit=1)
            except ValueError:
                continue
            if name.startswith("llamacpp:"):
                try:
                    scalars[name] = float(val)
                except ValueError:
                    pass
        if not scalars:
            return base
        base["tok_s"] = scalars.get("llamacpp:tokens_per_second")
        base["ttft_s"] = scalars.get("llamacpp:time_to_first_token")
        base["prompt_tokens_total"] = int(scalars.get("llamacpp:prompt_tokens_total", 0))
        base["generation_tokens_total"] = int(scalars.get("llamacpp:tokens_predicted_total", 0))
        return base