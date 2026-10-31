"""llmw — Local LLM workflow orchestrator for vLLM on Linux + LAN client.

Public surface: import directly from submodules. The package is import-light;
torch/vllm are never imported in-process — vLLM runs as a subprocess.
"""

__version__ = "0.1.0"
