# llmw — self-hosted LLM server for a multi-GPU box

llmw turns a Linux machine with several GPUs (the author's: 4x RTX 3090, joined in NVLink pairs) into a private, OpenAI-compatible AI server for the whole local network. Any laptop or tool on the LAN can use it like a hosted API, but there is no cloud involved and no data leaves the network.

## What it does

- Serves open models through vLLM or llama.cpp: two engine adapters behind one interface.
- Reads the GPU NVLink topology (the fast links between card pairs) and automatically picks the tensor/pipeline-parallel layout (how a model is split across GPUs), GPU memory use and context length.
- Admin API (FastAPI, bearer-token auth) for pull / plan / use / stop / status, next to the standard OpenAI-compatible data API.
- Runs as a systemd user service and re-adopts a model that is still running after a daemon restart.
- Model catalog that self-heals its metadata (size, context length) from the files on disk.
- Terminal UI (Textual) and a built-in tool-using chat agent.
- Windows PowerShell client.

## Tests

283 tests (pytest), all passing.

## Built with

Python, FastAPI, vLLM, llama.cpp, pynvml, Textual, systemd.

## Quick start

```bash
# All commands assume the existing venv at /home/user/.venv
source /home/user/.venv/bin/activate

# 1. Health check
llmw doctor

# 2. Pull a model (example — pick one from the list below)
llmw pull Qwen/Qwen2.5-Coder-32B-Instruct-AWQ

# 3. Preview the autoconfig (no spinup)
llmw plan Qwen/Qwen2.5-Coder-32B-Instruct-AWQ

# 4. Serve it (also starts the admin daemon if desired)
llmw daemon --detach
llmw use Qwen/Qwen2.5-Coder-32B-Instruct-AWQ

# 5. From any LAN client (Windows, laptop, etc):
#    export OPENAI_BASE_URL=http://192.168.1.10:8000/v1
#    export OPENAI_API_KEY=$(llmw token show)
#    Any OpenAI SDK / Cursor / aider config now hits this server.

# 6. Swap models
llmw use casperhansen/llama-3.3-70b-instruct-awq

# 7. Stop
llmw stop          # stop vLLM, leave daemon running
llmw down          # stop everything
```

## Recommended starting models for 4× RTX 3090 (96 GB)

vLLM works best with **safetensors** weights; GGUF models are served by the llama.cpp engine. For 96 GB VRAM total, anything up to ~150 B at INT4-AWQ fits comfortably — or up to ~70 B dense in BF16 — on NVLink-paired tensor-parallelism. (Autoconfig currently has an NVLink-pair-aware topology path: see `docs/CLUB3090_REVIEW.md`.)

**Coding (priority):**

| Repo | Approx VRAM | Why |
|---|---|---|
| `Qwen/Qwen2.5-Coder-32B-Instruct-AWQ` | ~18 GB + KV | best-in-class 32B coder, fits on 1 GPU |
| `Qwen/Qwen2.5-Coder-7B-Instruct` (fp16) | ~14 GB | fast iteration, single GPU |
| `bartowski/DeepSeek-Coder-V2-Lite-Instruct-AWQ` | ~10 GB | MoE, very fast tokens/sec |

**General reasoning / chat:**

| Repo | Approx VRAM | Why |
|---|---|---|
| `Qwen/Qwen2.5-72B-Instruct-AWQ` | ~40 GB | flagship 72B at INT4 |
| `casperhansen/llama-3.3-70b-instruct-awq` | ~40 GB | already in your old library |
| `Qwen/Qwen2.5-32B-Instruct-AWQ` | ~18 GB | leaves headroom for long context |

**MoE (best tokens/sec/$):**

| Repo | Approx VRAM | Why |
|---|---|---|
| `Qwen/Qwen3-Coder-30B-A3B-Instruct` (fp16) | needs ~60 GB; doesn't fit | use AWQ variant if you find one |

**Verifying a candidate before pulling:**

```bash
llmw pull <repo>           # downloads
llmw plan <repo>           # see the autoconfig flags
llmw ask-claude <repo>     # prints a prompt you can paste to me if you want a second opinion
```

If you find a quantization format `llmw plan` doesn't recognize, run `llmw ask-claude <repo>` and paste its output to a Claude session; I'll output overriding flags you can pass via `llmw use <repo> --tp 2 --max-model-len 16384` etc.

## What gets auto-configured

For each model `llmw plan`/`llmw use` produces flags like:

```
--model <local path>
--tensor-parallel-size {1, 2}       # 2 when model ≥ 20 GB or quantized
--gpu-memory-utilization 0.85       # clamped from free/total VRAM
--dtype bfloat16                    # Ampere supports it
--quantization {awq|gptq|...}       # detected from HF config.json
--kv-cache-dtype auto               # FP8 KV requires CC ≥ 8.9; you have 8.6
--max-model-len <N>                 # min(model max, KV-cache budget estimate)
--host 0.0.0.0 --port 8000
--served-model-name <repo>
--api-key sk-llmw-…                 # same token as admin daemon
```

You can override anything via CLI flags (`--tp`, `--max-model-len`) or the `overrides` field on `POST /serve`.

## File layout

```
/home/user/llm_workflow/
├── llmw/                       (Python package, editable-installed)
│   ├── cli.py                  argparse entry point (`llmw …`)
│   ├── daemon.py               FastAPI admin (:8001)
│   ├── client.py               HTTP client used by CLI when daemon is up
│   ├── backends/vllm.py        subprocess lifecycle for vLLM
│   ├── autoconfig.py           heuristics → CLI args (incl. NVLink pairs + TP-divisibility guard)
│   ├── hardware.py             pynvml profiler
│   ├── catalog.py              model registry (JSON, atomic writes)
│   ├── downloader.py           HF hub snapshot_download w/ locks
│   ├── tokens.py               sk-llmw-* generator + HF token
│   ├── env.py                  LD_LIBRARY_PATH fix for vLLM subprocess
│   ├── config.py               paths + ports + GPU labels + env-var overrides
│   └── tui/                    `llmw tui` — keyboard-driven LM manager
│       ├── models.py           frozen DTOs (the only thing crossing layers)
│       ├── glue.py             wire dict → DTO, pure
│       ├── workers.py          owns AdminClient + every timeout + typed errors
│       ├── probe.py            "may I start the daemon?" from local facts
│       ├── logtail.py          seek-tail of a serving log
│       ├── logs.py             ring buffer + data/logs/tui.log
│       └── screens/            dashboard · model_list · deploy · report · quit
├── data/
│   ├── models/                 HF snapshots (HF_HOME points here)
│   ├── catalog.json            model registry
│   ├── api_token               sk-llmw-* (chmod 0600)
│   ├── logs/                   vLLM stdout + daemon stdout
│   └── run/                    pid files + active.json
├── docs/CLUB3090_REVIEW.md     rig verification + club-3090 reference transfer (2026-08-08)
├── windows/                    (companion stub — see windows/README.md)
├── pyproject.toml
└── README.md
```

## `llmw tui` — the manager UI

```bash
pip install -e '.[tui]'        # textual>=8,<9
llmw tui                       # attaches to a running daemon, or starts one
llmw tui --no-autostart        # fail instead of starting a daemon
```

| key | does |
|---|---|
| `r` | refresh telemetry now |
| `m` | MODEL LIST — deploy a downloaded model (`r` refreshes, `enter` deploys) |
| `s` | stop the served model and verify the VRAM came back |
| `p` | REPORT — snapshot as pasteable text, `s` saves to `data/reports/` |
| `q` | stop the model, verify VRAM, exit — **daemon keeps running** |
| `Q` | the above, and shut the admin daemon down too (LAN clients lose the API) |

Behaviour worth knowing:

- **It never exits on a failed stop.** If `/stop` errors or times out, QUIT says so
  and stays open — the daemon is the only thing that can free that VRAM.
- **It refuses to deploy a repo that is not downloaded**, because `/serve` would
  silently start a multi-hour download. Use `llmw pull <repo>` first.
- **Autostart is guarded.** If a model is alive but not yet answering `/health`
  (i.e. loading weights), starting the daemon would kill it — the TUI refuses and
  tells you to wait or run `llmw daemon` deliberately.
- **It never kills other people's GPU processes.** Contention is reported; run
  `llmw use --preempt <repo>` from a text console if you really want that.
- Everything it does is logged to `data/logs/tui.log` (1 MB × 2) and the last six
  lines show in the footer.
- Physical GPU labels ("ROG PCIe1") come from `config.GPU_LABELS`; on another rig
  set `LLMW_GPU_LABELS="0=cardA,1=cardB"`.

## Why two ports (8000 + 8001)?

- `:8000` is **vLLM's own OpenAI server**. We don't proxy it — your LAN clients talk to it directly, bearer-authenticated with the same `sk-llmw-*` token.
- `:8001` is the **admin daemon** — model pull/swap/list/plan/status. Separate process, separate concern. Stays up across model swaps; vLLM restarts under it.

Both bind `0.0.0.0` so anything on `192.168.1.10/24` can reach them. Lock down with a firewall if untrusted devices share the subnet.

## Notes on GGUF models

GGUF files are not used by the vLLM engine (it expects safetensors); serve them through the llama.cpp engine instead, or pull the safetensors AWQ/GPTQ variant of the same model family.

## Known gotcha — LD_LIBRARY_PATH

The host has `LD_LIBRARY_PATH=/usr/local/cuda-12.8/lib64` set system-wide. Torch 2.10 in this venv ships its own CUDA 12.9 libs as wheels, and a `libnvJitLink.so.12` mismatch breaks `import vllm` otherwise. `llmw/env.py` prepends the wheel `nvidia/*/lib` dirs whenever we spawn vLLM — so the import works inside the subprocess even though it would fail at the bare shell. Don't strip this if you customize the launcher.

## License

MIT. See [LICENSE](LICENSE).
