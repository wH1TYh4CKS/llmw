"""vLLM serving backend — thin subclass over the shared lifecycle.

Only the engine-specific parts live here: the launch command and the
Prometheus /metrics scrape.
"""
from __future__ import annotations

import re
import sys
import time
from typing import Any

import requests

from llmw.backends.base import ActiveState, SubprocessBackend

VLLM_MODULE = "vllm.entrypoints.openai.api_server"


class VllmBackend(SubprocessBackend):
    engine = "vllm"

    def build_command(self, args: list[str], binary: str | None = None) -> list[str]:
        return [sys.executable, "-m", VLLM_MODULE, *args]

    def parse_metrics(self, state: ActiveState) -> dict[str, Any]:
        """Parse vLLM Prometheus /metrics. Returns key scalars only.

        Counters: prompt_tokens_total, generation_tokens_total, request_success_total
        Gauges:   num_requests_running, num_requests_waiting, gpu_cache_usage_perc
        Histograms (avg = sum/count): time_to_first_token, time_per_output_token, e2e_request_latency
        """
        import re
        try:
            r = requests.get(f"http://127.0.0.1:{state.port}/metrics", timeout=3)
            r.raise_for_status()
        except requests.RequestException as exc:
            return {"available": False, "engine": self.engine, "error": str(exc)}

        body = r.text
        scalars: dict[str, float] = {}
        # Sum across labels for each base metric name.
        line_re = re.compile(r"^(vllm:[\w_]+)\{[^}]*\}\s+([0-9eE.+\-]+)\s*$")
        for line in body.splitlines():
            m = line_re.match(line)
            if not m:
                continue
            name, val = m.group(1), m.group(2)
            try:
                v = float(val)
            except ValueError:
                continue
            scalars[name] = scalars.get(name, 0.0) + v

        def hist_avg(prefix: str) -> float | None:
            s = scalars.get(prefix + "_sum")
            c = scalars.get(prefix + "_count")
            if s is None or not c:
                return None
            return s / c

        return {
            "available": True,
            "engine": self.engine,
            "running": int(scalars.get("vllm:num_requests_running", 0)),
            "waiting": int(scalars.get("vllm:num_requests_waiting", 0)),
            "kv_cache_pct": round(
                (scalars.get("vllm:kv_cache_usage_perc") or scalars.get("vllm:gpu_cache_usage_perc") or 0) * 100, 1,
            ),
            "prompt_tokens_total": int(scalars.get("vllm:prompt_tokens_total", 0)),
            "prompt_tokens_cached": int(scalars.get("vllm:prompt_tokens_cached_total", 0)),
            "generation_tokens_total": int(scalars.get("vllm:generation_tokens_total", 0)),
            "requests_total": int(scalars.get("vllm:request_success_total", 0)),
            "ttft_avg_s": hist_avg("vllm:time_to_first_token_seconds"),
            "tpot_avg_s": hist_avg("vllm:inter_token_latency_seconds") or hist_avg("vllm:time_per_output_token_seconds"),
            "e2e_latency_avg_s": hist_avg("vllm:e2e_request_latency_seconds"),
            "ts": time.time(),
        }