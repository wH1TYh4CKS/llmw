# llmw — Command & Debug Reference (Linux server)

Quick reference for daily ops + debugging. Companion: `windows/COMMANDS.md` for the PS client.

All commands assume:
```bash
source /path/to/venv/bin/activate
```

---

## Daily workflow

| Task | Command |
|---|---|
| Health check | `llmw doctor` |
| Hardware probe | `llmw hw` |
| Install + start systemd user service | `llmw service install` |
| Service status / logs | `llmw service status` / `llmw service logs -f` |
| Uninstall service | `llmw service uninstall` |
| Foreground daemon (debug) | `llmw daemon` |
| Stop vLLM only (keep daemon) | `llmw stop` |
| Stop everything (and uninstall) | `llmw down` |
| Current state | `llmw status` |
| Tail vLLM log | `llmw logs -f` |
| Re-derive catalog from disk | `llmw refresh` (or `llmw refresh <repo>`) |
| Chat one-shot (streaming) | `llmw chat "your prompt"` |
| Chat REPL (multi-turn) | `llmw chat` |
| Print OpenAI env exports | `llmw env` (or `eval $(llmw env)`) |
| Manager TUI (dashboard, deploy, stop, report) | `llmw tui` |
| Live GPU monitor + vLLM benchmark | `llmw monitor` |
| One-shot snapshot | `llmw monitor --once` |
| Custom refresh | `llmw monitor --interval 1` |

### `llmw tui` — the manager UI

```bash
pip install -e '.[tui]'    # one time: textual>=8,<9
llmw tui                   # attaches to a running daemon, starts one if safe
llmw tui --no-autostart    # fail instead of starting a daemon
```

| key | does |
|---|---|
| `r` | refresh telemetry now |
| `m` | MODEL LIST → `r` refresh, `enter` deploy, `esc` close |
| `s` | stop the served model + verify VRAM came back (stays in the UI) |
| `p` | REPORT → `s` saves to `data/reports/report-<ts>.txt` |
| `q` | stop model, verify VRAM, exit — **daemon keeps running** |
| `Q` | same, and shut the admin daemon down (LAN clients lose the API) |

Deploy wizard: `enter` on a row → plan (TP/PP/ctx/GPUs + warnings, and it names
the model that is about to be stopped) → Confirm → live log tail until healthy.
Pressing Confirm twice does nothing: a second `/serve` would SIGTERM the model
the first one just launched.

Refusals you will hit, and why:

| you see | reason |
|---|---|
| `not downloaded — run llmw pull <repo>` | `/serve` on an absent repo starts a multi-hour download inside the request |
| `pid N holds active.json and is not answering /health` | that model is loading weights; starting the daemon would kill it. Wait, or `llmw daemon` deliberately |
| `stop failed … NOT exiting` | the model may still hold VRAM and the daemon is the only thing that can free it |
| `daemon rejected our token` | daemon is running under a different `LLMW_DATA` (systemd unit vs your shell) |
| `unknown — daemon predates this build` | old daemon without `downloaded` in `/catalog`; restart it |

Logs: `data/logs/tui.log` (1 MB × 2); last 6 lines also show in the footer.
Other rig? `LLMW_GPU_LABELS="0=cardA,1=cardB"` overrides the physical labels.

### One-time service setup

```bash
llmw service install                              # writes ~/.config/systemd/user/llmw-daemon.service, enables + starts it
sudo loginctl enable-linger $USER                 # survive logout (one time, system-wide)
```

The service unit uses `KillMode=process` — a daemon restart (`systemctl --user restart llmw-daemon`) only kills the FastAPI process; the vLLM subprocess survives and gets re-adopted by `recover.reconcile_on_startup()` when the daemon comes back up. Use `llmw stop` to explicitly tear vLLM down.

### Monitor output explained

```
GPU  name      util   VRAM       temp  power     clocks
#0   RTX 3090  100%   23.4/24GB  55°C  342/350W  1890/9501
#1   RTX 3090  100%   23.2/24GB  57°C  320/350W  1800/9501

=== vLLM benchmark ===
queue:        running=2  waiting=1  total_served=10
KV cache:     ░░░░░░░░░░ 12.4%
throughput:   prompt= 220.0 tok/s   gen=  74.5 tok/s   (since last refresh)
totals:       prompt=449  gen=2435  cached=208 (46.3% hit)
latency avg:  TTFT=229 ms   TPOT=150.2 ms (6.7 tok/s/req)   e2e=36.05s
```

- **running / waiting** — in-flight + queued requests
- **total_served** — completed requests since vLLM start
- **KV cache** — fraction of vLLM's reserved KV pool currently allocated
- **throughput** — prompt-tokens + gen-tokens per second between this refresh and the last (interval-relative rate)
- **cached %** — prefix-cache hit rate (system prompt reuse, multi-turn chats)
- **TTFT** — time-to-first-token avg (prefill latency)
- **TPOT** — time-per-output-token avg (decode pace; `1/TPOT` = single-stream tok/s)
- **e2e** — total request latency avg

---

## Model discovery & catalog

| Task | Command |
|---|---|
| Search HF Hub | `llmw search "qwen coder" --limit 10 --quant awq` |
| Fit-only (whittle to models that load on your GPUs) | `llmw search "mixtral" --fit` |
| Skip size lookup (10x faster, no fit/MoE) | `llmw search llama --no-enrich` |
| Search JSON | `llmw search llama-3.3 --quant awq --json` |
| Include GGUF (not vLLM-compatible) | `llmw search bartowski --include-gguf` |
| Pull model | `llmw pull Qwen/Qwen2.5-Coder-32B-Instruct-AWQ` |
| List local catalog | `llmw list` |
| Info on one repo | `llmw info <repo>` |
| Remove from catalog (files stay) | `llmw remove <repo>` |
| Preview launch flags | `llmw plan <repo>` |
| Ask Claude for unknown model | `llmw ask-claude <repo>` |

### Search filters

- `--quant awq|gptq|fp8|int4|int8|fp16` — only this quantization
- `--sort downloads|likes|trendingScore|lastModified` (default: downloads)
- `--limit N` (default 20)
- `--fit` — only repos whose weights fit on your hardware (server-side HW probe + 85% VRAM budget)
- `--no-enrich` — skip per-model size fetch (fast, no MoE/fit annotations)
- `--include-gguf` — include GGUF (vLLM ignores; for reference only)

### Output columns

```
repo                                       dl       size  quant   moe  fit  gated
Qwen/Qwen2.5-Coder-32B-Instruct-AWQ  1205368   18.0GB    awq     no   yes  no
QuantTrio/Qwen3-Coder-30B-A3B-AWQ     612866   15.7GB    awq    yes   yes  no
```

- `size` = sum of `.safetensors` files in the repo (best estimate of VRAM weight footprint)
- `moe` = detected from tags (`moe`, `mixtral`, `mixture-of-experts`) or repo name (`A\d+B` pattern)
- `fit` = `size_gb ≤ total_vram_gb × LLMW_FIT_VRAM_FRACTION` (default 0.95; headless server can run hot — assumes tensor-parallel across NVLink GPUs)
- `?` = unknown (rare; HF API didn't expose size, or `--no-enrich`)

---

## Serve / swap models

```bash
llmw use <repo>                          # autoconfigured launch (fp8 KV + NVLink PP/TP + auto parser)
llmw use <repo> --preset general         # default
llmw use <repo> --preset code            # max-num-seqs=2, tuned for IDE coding agents
llmw use <repo> --preset multi           # max-num-seqs=4, multi-stream, ctx capped 64K
llmw use <repo> --tp 2                   # tensor-parallel-size override
llmw use <repo> --pp 2                   # pipeline-parallel-size override
llmw use <repo> --tp 2 --pp 2            # 4-GPU PP=2/TP=2 (use on NVLink-pair rigs)
llmw use <repo> --max-num-seqs 32        # cap concurrent sequences
llmw use <repo> --max-model-len 16384    # cap context
llmw use <repo> --kv-cache-dtype fp16    # disable fp8 KV (rarely needed)
llmw use <repo> --no-tool-calls          # disable auto --tool-call-parser
llmw use <repo> --custom-all-reduce      # opt-back-in to vLLM custom AR (autoconfig disables it when PP>1 or VISIBLE_DEVICES remapped)
llmw use <repo> --no-wait                # return immediately
llmw use <repo> --timeout 900            # wait up to 15 min
```

### What autoconfig does

- **NVLink-pair PP/TP**: when GPUs are paired via NVLink (2+ pairs of equal size) and the model needs more than one pair, picks `--tensor-parallel-size pair_size --pipeline-parallel-size num_pairs` and sets `CUDA_VISIBLE_DEVICES=<interleaved>` so TP groups land inside NVLink pairs and PP crosses PCIe. On the local 4-GPU rig with pairs (0,2)(1,3): `CUDA_VISIBLE_DEVICES=0,2,1,3` → TP groups (0,2) and (1,3).
- **Single-pair fast path**: model fits in one NVLink pair → `--tp pair_size --pp 1` with `CUDA_VISIBLE_DEVICES` exposing only that pair. Lower latency than crossing PP.
- **Mandatory PP companions** (emitted only when PP>1 or VISIBLE_DEVICES remapped):
  - `--disable-custom-all-reduce` — works around vLLM custom-AR crash when VISIBLE_DEVICES is remapped.
  - `--max-num-seqs 32` — caps sampler memory; default 256 OOMs PP-last stage on 24 GB GPUs at util ≥ 0.88.
  - `--gpu-memory-utilization 0.88` — capped (heuristic would say 0.93) because PP-last stage needs sampler headroom.
  - `NCCL_P2P_LEVEL=NVL` — force NCCL to prefer NVLink for TP collectives.
  - `PYTORCH_ALLOC_CONF=expandable_segments:True` — reduces fragmentation under long contexts.
- **`--kv-cache-dtype fp8`** (e5m2 on Ampere CC≤8.6, e4m3 on Hopper+). ~40% KV-pool savings vs fp16.
- **`--enable-auto-tool-choice --tool-call-parser <X>`** auto-set when repo matches:
  - `qwen3_coder` → Qwen2.5-Coder / Qwen3-Coder / Qwen3.6
  - `llama3_json` → Llama-3.x
  - `mistral` → Mistral / Mixtral
  - `hermes` → DeepSeek-Coder / Hermes-* (Hermes tool schema)
  - `phi3` → Phi-3.x
  - `granite` → IBM Granite
- Presets append `--max-num-seqs N` (concurrency) and clamp context.

Swap is atomic: previous vLLM killed before new starts.

### Manually overriding PP/TP

Non-NVLink rigs, exotic topologies, or single-pair-but-want-PP cases:

```bash
# 4 GPUs, no NVLink, force pipeline-only:
llmw use <repo> --tp 1 --pp 4

# 2 NVLink pairs but force TP=4 (slower but simpler):
llmw use <repo> --tp 4 --pp 1

# Disable autoconfig's --disable-custom-all-reduce on a topology that supports it:
llmw use <repo> --tp 2 --pp 2 --custom-all-reduce
```

When overriding, autoconfig still emits the env vars (`CUDA_VISIBLE_DEVICES`, `NCCL_P2P_LEVEL`, etc.) so launches stay reproducible.

---

## Agent (tool-calling loop)

`llmw agent` runs a loop over whatever model is currently served: the model asks
for a tool, we run it, the result goes back, repeat until it answers.

| Task | Command |
|---|---|
| One-shot task | `llmw agent "what does loop.py return on timeout?"` |
| REPL (keeps history) | `llmw agent` |
| Fence it to a directory | `llmw agent --root ~/some-repo "..."` |
| Watch it as pinball | `llmw agent --pinball "..."` |
| From the manager UI | `llmw tui`, then press `a` |

Progress goes to **stderr**, the answer to stdout — `llmw agent "..." > answer.txt`
keeps only the answer.

### Tools the model gets

`read_file`, `grep`, `list_dir` — read-only, all rooted at `--root` (default:
cwd). Paths resolving outside the root are refused, and every result is
truncated to 4 000 chars so one `cat` of a big log cannot eat the context window.

`bash` is **off by default**. `llmw agent --allow-bash` adds it, and then you see
each command and answer y/n before it runs (no terminal means no). Approved
commands run in a normal shell and can change files and leave the root: the
program-name filter (`sudo`, `rm`, `systemctl` ...) is a convenience, not a
fence, and `ls; rm x` gets past it. Approve only what you would type yourself.
`--allow-bash` cannot be used with `--pinball`.

### Flags

| Flag | Default | Meaning |
|---|---|---|
| `--max-steps` | 12 | tool-call budget for one task; hitting it ends the run |
| `--max-tokens` | 1024 | per model reply |
| `--temperature` | 0.0 | |
| `--think` | off | let the model emit reasoning first (slower) |
| `--allow-bash` | off | add a shell tool; asks y/n for every command |

### The pinball screen

Same run, two renderings, side by side: the board on the left is a metaphor, the
transcript on the right is the literal event stream.

Read the machine top to bottom, like a river:

| What you see | What it is |
|---|---|
| `⟪ your question ⟫` drawn into the plunger | the cutscene — the task loading |
| the ball falling, deflecting off pins | the loop running; every pin it touches is a tool |
| `◉` lighting amber → green/red | a tool dispatched, then its result (caption above it) |
| the side bars `▰` firing `▲` | the ball hit the bottom with the loop **not done** — kicked back up for another pass |
| the centre gate `▬` dissolving | a final answer exists; the chute is open |
| the ball running out the middle | the answer leaving the machine, into the tray |

One lap of the machine is one trip of the ball, not necessarily one step of the
loop — the header shows both (`step 2/6 · lap 3`). A run whose tools all return
fast finishes in a single clean drop, which is the honest picture of what
happened; a long run laps several times.

The board lags the transcript by a few frames on purpose — watching them
disagree is the point. Requires the `tui` extra.

---

## Tokens

| Task | Command |
|---|---|
| Print API token | `llmw token show` |
| Rotate API token | `llmw token rotate` |
| Set HF token (gated models) | `llmw token set-hf <hf_xxx>` |

API token is in `data/api_token` (chmod 0600). Rotate invalidates LAN clients.

---

## Endpoints

| Plane | Port | Purpose |
|---|---|---|
| Admin daemon | `:8001` | model pull/swap/list/plan/search/status |
| vLLM (OpenAI) | `:8000` | `/v1/chat/completions`, `/v1/models` |

Both bind `0.0.0.0`. Bearer auth = same `sk-llmw-*` token.

### Test endpoints directly

```bash
TOK=$(llmw token show)

# admin
curl -s -H "Authorization: Bearer $TOK" http://127.0.0.1:8001/status | jq

# search
curl -s -H "Authorization: Bearer $TOK" \
  "http://127.0.0.1:8001/search?q=qwen-coder&limit=5&quant=awq" | jq

# vLLM models list
curl -s -H "Authorization: Bearer $TOK" http://127.0.0.1:8000/v1/models | jq

# inference
curl -s -H "Authorization: Bearer $TOK" -H "Content-Type: application/json" \
  http://127.0.0.1:8000/v1/chat/completions \
  -d '{"model":"<repo>","messages":[{"role":"user","content":"hi"}],"max_tokens":50}'
```

---

## Editor wiring

Set client env once:
```
OPENAI_BASE_URL=http://<server-ip>:8000/v1
OPENAI_API_KEY=$(llmw token show)
```

| Tool | Config |
|---|---|
| Cursor | Settings → Models → Override OpenAI Base URL `http://<server-ip>:8000/v1`, paste token as API key, model = `<served-model-name>` |
| aider | `aider --openai-api-base http://<server-ip>:8000/v1 --openai-api-key $TOK --model openai/<repo>` |
| Continue.dev | `config.json` provider: `apiBase`, bearer, `model` = `<served-model-name>` |
| OpenAI SDK | Set env vars → "just works" |

---

## Debugging

### Daemon won't start
```bash
ls /path/to/llmw/data/run/         # old pid file?
cat /path/to/llmw/data/run/admin_daemon.pid
ps -p $(cat data/run/admin_daemon.pid)        # alive?
rm data/run/admin_daemon.pid                  # if stale
llmw daemon --detach
```

Check daemon log:
```bash
ls -t data/logs/daemon-*.log | head -1 | xargs tail -50
```

### vLLM won't become healthy
```bash
llmw logs -f                                  # tail current
# OOM? lower --max-model-len or --gpu-memory-utilization (via overrides)
# import error? — re-check llmw doctor for vllm import + LD_LIBRARY_PATH
```

### Port already in use
```bash
ss -tlnp | grep -E ':800[01]'                 # what's holding it
lsof -i :8000                                 # alt
fuser -k 8000/tcp                             # nuke (careful)
```

### LD_LIBRARY_PATH / libnvJitLink mismatch
Symptom: `import vllm` works inside `llmw doctor` but not bare shell.
Don't touch — `llmw/env.py` prepends wheel CUDA libs only when spawning vLLM.

### Model download stalls
```bash
ls -la data/models/<Repo__Name>/.hf/          # in-progress locks
rm data/models/<Repo__Name>/.hf/*.lock        # only if download crashed
llmw pull <repo>                              # resumes via hf_hub
```

For gated models: `llmw token set-hf hf_xxx` first.

### GPU stuck / VRAM not freed
```bash
nvidia-smi
sudo fuser -v /dev/nvidia*                    # who holds GPUs
llmw stop && sleep 5 && llmw status
# nuclear:
pkill -9 -f vllm
```

### Daemon up but commands hang
```bash
curl -s http://127.0.0.1:8001/health          # should return {"ok":true}
# if no — daemon process zombie:
llmw down
llmw daemon --detach
```

### Wrong model loaded after `use`
```bash
llmw status                                   # check .repo field
# old subprocess still alive on weird port?
ss -tlnp | grep python
```

### Catalog corruption
```bash
cp data/catalog.json data/catalog.json.bak
python -c "import json; json.load(open('data/catalog.json'))"   # validate
# rebuild from disk:
ls data/models/                               # source of truth
# re-add manually via `llmw pull` (idempotent)
```

---

## Tunables (env vars on Linux server)

Defaults assume a **headless** Linux box — no Xorg/Wayland eating VRAM, no display compositor. If you ever add a desktop, dial these down.

| Var | Default | Meaning |
|---|---|---|
| `LLMW_GPU_UTIL_MAX` | `0.97` | upper clamp on `--gpu-memory-utilization` (vLLM weights+KV+activations) |
| `LLMW_GPU_UTIL_MIN` | `0.92` | lower clamp (when free VRAM is constrained) |
| `LLMW_VRAM_HEADROOM` | `0.4` | GB reserved per GPU (subtracted before util calc) |
| `LLMW_FIT_VRAM_FRACTION` | `0.95` | search `--fit` budget = `total_vram × this` |
| `LLMW_VLLM_PORT` | `8000` | OpenAI plane |
| `LLMW_ADMIN_PORT` | `8001` | control plane |
| `LLMW_ADVERTISED` | `localhost` | LAN IP advertised in `doctor` output |

Override by exporting before `llmw daemon` / `llmw use`:
```bash
export LLMW_FIT_VRAM_FRACTION=0.90    # leave more headroom for Docker GPU jobs
llmw down && llmw daemon --detach
```

⚠ Docker containers on **CPU only** don't touch GPU — they live in system RAM. Don't worry about them affecting vLLM throughput. Only `--gpus all` containers would compete; avoid those on this box.

---

## File layout

```
/path/to/llmw/
├── llmw/                       # Python package (editable install)
├── data/
│   ├── models/                 # HF snapshots
│   ├── catalog.json            # registry
│   ├── api_token               # sk-llmw-... (chmod 0600)
│   ├── logs/                   # vllm-*.log, daemon-*.log
│   └── run/                    # pid files, active.json
└── windows/                    # PS client
```

---

## Recommended models for 2× RTX 3090 (48 GB)

| Repo | VRAM | Use |
|---|---|---|
| `Qwen/Qwen2.5-Coder-32B-Instruct-AWQ` | ~18 GB | coding |
| `Qwen/Qwen2.5-Coder-7B-Instruct` | ~14 GB | coding (fast) |
| `Qwen/Qwen2.5-72B-Instruct-AWQ` | ~40 GB | general |
| `casperhansen/llama-3.3-70b-instruct-awq` | ~40 GB | general (Llama) |

Use `llmw search` to discover more — filter `--quant awq` for sweet spot on 3090.
