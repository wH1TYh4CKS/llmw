# llmw — self-hosted LLM server for a multi-GPU box

llmw turns a Linux machine with several NVIDIA GPUs (the author's: 4x RTX 3090, joined in NVLink pairs) into a private, OpenAI-compatible AI server for the local network. It picks the GPUs, the split and the context length for each model, starts vLLM or llama.cpp, and exposes the usual `/v1` API. Nothing leaves the network.

See what it decides without a GPU or a model: `python tools/plan_demo.py` (output below).

## Install

Python 3.10 or newer, Linux.

```bash
git clone https://github.com/wH1TYh4CKS/llmw.git && cd llmw
python3 -m venv .venv && source .venv/bin/activate
pip install -e '.[tui,dev]'      # the llmw command, terminal UI, test tools
llmw --help
python -m pytest -q              # no GPU, server or network needed
```

Serving a model also needs the engine on the server: `pip install vllm` (GPU, CUDA) and/or a `llama-server` binary from llama.cpp. `llmw doctor` checks only the vLLM side: that the data folder is writable, a GPU is detected, `import vllm` works, the API token (created if missing) and the Hugging Face token exist, and the systemd service is active; it also reports whether the admin daemon answers. It does not look for a `llama-server` binary or `llama-cpp-python`.

## What it does

- Serves open models through vLLM or llama.cpp: two engine adapters behind one interface (`--engine auto|vllm|llama-cpp`; a `.gguf` file selects llama.cpp).
- Reads the GPU NVLink topology (the fast links between card pairs) and picks the tensor/pipeline-parallel layout (how a model is split across GPUs), GPU memory use and context length.
- Admin API (FastAPI, bearer-token auth) for pull / plan / use / stop / status, next to the standard OpenAI-compatible data API.
- Runs as a systemd user service. A model that is still answering `/health` after a daemon restart is re-adopted; one that is not is stopped (see `KNOWN_ISSUES.md`).
- Model catalog that rebuilds its metadata (size, context length) from the files on disk.
- Terminal UI (Textual) and a built-in tool-using chat agent.
- Windows PowerShell client.

## What the planner decides

`python tools/plan_demo.py 29` on a simulated box of four 24 GB cards with NVLink pairs (0,2) and (1,3), for a 29 GB AWQ model (run on this branch):

```
NVLink pairs available; model 29.0GB fits one pair → TP=2 PP=1, CUDA_VISIBLE_DEVICES=0,2
disable-custom-all-reduce (NVLink-remap + PP gotcha)
gpu-memory-utilization=0.95 (free/total per GPU)
quantization=awq_marlin (mapped from catalog awq; marlin kernel — bf16-safe + faster)
kv-cache-dtype=fp8 (e5m2 on Ampere)
```

A 57 GB model on the same box gets TP=2 PP=2 over all four cards (`python tools/plan_demo.py 57`). `llmw plan <repo>` does the same for a downloaded model on the real hardware. These plans are produced by the planner; no model was served for this README.

## Quick start (on the GPU server)

```bash
llmw doctor                                   # health check
llmw pull Qwen/Qwen2.5-Coder-32B-Instruct-AWQ
llmw plan Qwen/Qwen2.5-Coder-32B-Instruct-AWQ   # preview the flags, no start
llmw daemon --detach                          # admin API on :8001
llmw use Qwen/Qwen2.5-Coder-32B-Instruct-AWQ  # serve on :8000

# From another machine on the LAN:
#   export OPENAI_BASE_URL=http://<server-ip>:8000/v1
#   export OPENAI_API_KEY=$(llmw token show)  # run on the server

llmw stop          # stop the model, leave the daemon running
llmw down          # stop everything
```

`llmw use` on a model that is not downloaded yet starts the download inside the request when the daemon is running; run `llmw pull <repo>` first.

## Choosing a model

vLLM wants **safetensors** weights; GGUF models are served by the llama.cpp engine. Rule of thumb for weights: parameters in billions × bytes per weight (2 for BF16, about 0.5 for 4-bit), plus room for the KV cache. On 4× 24 GB (96 GB) that is roughly 40B parameters in BF16, or a 70B-class model at 4-bit. The sizes below are approximate download sizes, not measured here.

| Repo | Approx size | Note |
|---|---|---|
| `Qwen/Qwen2.5-Coder-32B-Instruct-AWQ` | ~18 GB + KV | 32B coder, fits on 1 GPU |
| `Qwen/Qwen2.5-Coder-7B-Instruct` (fp16) | ~14 GB | single GPU |
| `Qwen/Qwen2.5-72B-Instruct-AWQ` | ~40 GB | 72B at 4-bit |
| `casperhansen/llama-3.3-70b-instruct-awq` | ~40 GB | Llama 3.3 70B at 4-bit |
| `Qwen/Qwen2.5-32B-Instruct-AWQ` | ~18 GB | leaves headroom for long context |

Check a candidate before serving it:

```bash
llmw pull <repo>           # downloads
llmw plan <repo>           # shows the flags llmw would use, and warnings
llmw ask-claude <repo>     # prints a prompt describing the model and the hardware, to paste into any LLM chat for a second opinion
```

## What gets auto-configured

For each vLLM model `llmw plan`/`llmw use` produces flags like:

```
--model <local path>
--tensor-parallel-size / --pipeline-parallel-size   # from model size and NVLink pairs
--gpu-memory-utilization 0.95       # from free/total VRAM, clamped
--dtype bfloat16                    # when the cards support it
--quantization {awq_marlin|gptq|...}  # detected from the HF config.json
--kv-cache-dtype fp8                # fp8 (e5m2) on Ampere
--max-model-len <N>                 # min(model max, KV-cache budget estimate)
--host 0.0.0.0 --port 8000
--served-model-name <repo>
VLLM_API_KEY=sk-llmw-…             # environment, not a flag; same token as the admin daemon
```

The key is handed to vLLM and to the native `llama-server` through the environment (`VLLM_API_KEY`, `LLAMA_API_KEY`), so it is not in the process list. In the files, answers and screens llmw writes it shows as `***` (in `llmw doctor`, `llmw logs`, `llmw service logs`, `/logs/tail`, the deploy screen and what the agent's tools read, among others). The exceptions are `data/api_token`, where it is kept, and the three commands that print it because you ask for it: `llmw env`, `llmw token show` and `llmw token rotate`. A server may print its key into its own log; those log files are readable by their owner only. A key of your own, given as an override, is hidden in commands and files but not inside the log text of the server. It can still be read by the same user and by root in `/proc/<pid>/environ` and in `data/api_token`, and the Python llama.cpp server (`llama_cpp.server`) has no such variable, so there it stays on the command line and in `ps`.

You can override anything via CLI flags (`--tp`, `--max-model-len`) or the `overrides` field on `POST /serve`.

## Tests

```bash
pip install -e '.[tui,dev]'
python -m pytest -q
```

The tests run with no GPU, no server and no network. CI runs them on every push (`.github/workflows/ci.yml`).

## File layout

```
llmw/
├── llmw/                       (Python package)
│   ├── cli.py                  argparse entry point (`llmw …`)
│   ├── daemon.py               FastAPI admin (:8001)
│   ├── client.py               HTTP client used by CLI when daemon is up
│   ├── backends/               engine adapters: vllm.py, llama_cpp.py (base.py = shared subprocess lifecycle)
│   ├── autoconfig.py           heuristics → CLI args (incl. NVLink pairs + TP-divisibility guard)
│   ├── hardware.py             pynvml profiler
│   ├── catalog.py              model registry (JSON, atomic writes)
│   ├── downloader.py           HF hub snapshot_download w/ locks
│   ├── hub_search.py           Hugging Face search for `llmw search`
│   ├── preempt.py              opt-in `use --preempt`: free GPUs held by other processes
│   ├── recover.py              reconcile saved state with reality on daemon start
│   ├── service.py              systemd user-service install
│   ├── chat.py, agent/         `llmw chat` and the tool-calling `llmw agent`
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
├── data/                       (created at run time, git-ignored)
│   ├── models/                 HF snapshots (HF_HOME points here)
│   ├── catalog.json            model registry
│   ├── api_token               sk-llmw-* (chmod 0600)
│   ├── logs/                   vLLM stdout + daemon stdout
│   └── run/                    pid files + active.json
├── tests/                      pytest suite (no GPU needed)
├── tools/                      plan_demo.py (GPU-free planner demo), fixture capture, role helpers
├── windows/                    PowerShell client — see windows/README.md
├── pyproject.toml
├── COMMANDS.md                 command and debug reference
└── KNOWN_ISSUES.md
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

## `use --preempt` and `stop --restore`

`llmw use --preempt <repo>` stops the display manager, ends other programs on the NVIDIA cards,
then starts the model. If that fails, or is ended by Ctrl-C, SIGTERM or SIGHUP, the desktop is
started again, under the same rule as `llmw stop --restore`.

The desktop is started only when `nvidia-smi` lists no program on an NVIDIA card and llmw's two
state files, `data/run/active.json` and `data/run/serve.pid`, show no live server and nothing
unknown. It stays off, with the reason printed, when:

- a program is on a card, or a server named in either file is alive;
- `nvidia-smi` is missing, fails, does not answer or prints a line that cannot be read;
- a file is damaged, a server start did not finish, the two files name different servers, or
  `serve.pid` has a boot or start time that does not fit a process that may be a model server.
  In these cases `llmw use` and the daemon start no server either, and `use --preempt` refuses
  before it stops or ends anything. Run `llmw stop`: it removes the files when nothing lives,
  and otherwise prints why. Then run `llmw stop --restore` again;
- a `use --preempt` or another `stop --restore` is running.

One file never cancels what the other says. A state file of a server llmw cannot see (both files
missing or both wrong) cannot keep the desktop off; only `nvidia-smi` can then.

`llmw stop`, `stop --restore` and `use` end a recorded server, and print a `kill` command for one,
only when it is proven to be llmw's: `serve.pid` holds its current boot and start time, or it runs
detached from any terminal in `data/run`. No `kill` command is printed for other programs on the
cards; they are listed, and ending them is up to you.

`serve.pid` holds the boot and the start time of the server. After a reboot, or when another
program has the number, the record does not block if that program is clearly no model server:
its command line shows none, and it belongs to another user, or works outside `data/run`, or its
work folder cannot be read. A number that is now a thread counts as the program the thread
belongs to. A program of yours whose work folder and command line both cannot be read blocks.
The bare number of an older version is treated the same way. A live process that `active.json`
alone names does block.

`llmw stop --restore` exits with code 1 and keeps the saved state while the desktop stays off, so
it can be run again. It does the same when `data/preempt-state.json` is damaged: start the desktop
with `systemctl`, then remove that file. Without a running daemon, `--restore` removes no
unreadable state file in the same command. With a daemon, the daemon's stop may remove such a
file once nothing lives, and the desktop is then started in the same command.

## Why two ports (8000 + 8001)?

- `:8000` is **vLLM's own OpenAI server**. We don't proxy it — your LAN clients talk to it directly, bearer-authenticated with the same `sk-llmw-*` token.
- `:8001` is the **admin daemon** — model pull/swap/list/plan/status. Separate process, separate concern. Stays up across model swaps; vLLM restarts under it.

Both bind `0.0.0.0` so anything on your LAN can reach them. Lock down with a firewall if untrusted devices share the subnet.

## Notes on GGUF models

GGUF files are not used by the vLLM engine (it expects safetensors); serve them through the llama.cpp engine instead, or pull the safetensors AWQ/GPTQ variant of the same model family.

## Known gotcha — LD_LIBRARY_PATH

The host has `LD_LIBRARY_PATH=/usr/local/cuda-12.8/lib64` set system-wide. Torch 2.10 in this venv ships its own CUDA 12.9 libs as wheels, and a `libnvJitLink.so.12` mismatch breaks `import vllm` otherwise. `llmw/env.py` prepends the wheel `nvidia/*/lib` dirs whenever we spawn vLLM — so the import works inside the subprocess even though it would fail at the bare shell. Don't strip this if you customize the launcher.

## License

MIT. See [LICENSE](LICENSE).
