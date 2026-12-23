# llmw — Known Issues

## BUG: `llmw use` launches vLLM on the wrong GPU pair (ignores planned CUDA_VISIBLE_DEVICES)

**Filed:** 2026-06-26
**Severity:** performance (correctness of placement) — about 29% lower throughput under concurrency on the wrong pair (2.90 against 4.07 req/s, table below).

### Summary
On the 4× RTX 3090 rig (NVLink pairs `(0,2)` and `(1,3)`), `llmw use <model> --tp 2`
autoconfig correctly **plans** the NVLink pair but the running vLLM lands on the
**non-NVLinked** pair `(0,1)`. The launch plan's `CUDA_VISIBLE_DEVICES` is not
applied to the spawned vLLM subprocess, so vLLM falls back to grabbing the first
N visible GPUs.

### Evidence
- `llmw hw` detects topology correctly: `gpu0.nvlink_peers=[2]`, `gpu1.nvlink_peers=[3]`.
- `llmw use Qwen/Qwen3.6-27B-FP8 --tp 2 ... --dry-run` prints:
  `"env": { "CUDA_VISIBLE_DEVICES": "0,2", "NCCL_P2P_LEVEL": "NVL", ... }`
  and explanation `"... CUDA_VISIBLE_DEVICES=0,2"`.
- After the **real** `llmw use` (same args, shell also exported `CUDA_VISIBLE_DEVICES=0,2`),
  `nvidia-smi` shows the two TP ranks resident on **physical GPU0 + GPU1** (~22.5 GB each),
  GPU2 idle. `/proc/<vllm_pid>/environ` does **not** contain `CUDA_VISIBLE_DEVICES`.

### Why it hurts (double penalty)
- `GPU0↔GPU1` is `PHB` (PCIe through the CPU host bridge), not NVLink — TP all-reduce
  crosses PCIe every layer.
- Autoconfig also sets `NCCL_P2P_LEVEL=NVL`. On the non-NVLinked `(0,1)` pair this
  *disables* NCCL P2P entirely → all-reduce falls back to host-staged copies (worst case).

### Measured impact (Qwen3.6-27B-FP8, TP=2, fp8 KV, no-think SOAP gen, conc=16)
| pair | link | req/s | tok/s (agg) | p95 |
|------|------|-------|-------------|-----|
| 0,1  | PCIe/PHB | 2.90 | 380 | 5.53s |
| 0,2  | NVLink   | 4.07 | 530 | 3.99s |

≈ **+40% throughput, +39% tok/s, −28% p95** once correctly placed on the NVLink pair.
(conc=1 is equal — single-stream decode is memory-bound, all-reduce volume tiny.)

### Workaround
Launch vLLM directly with the env actually exported to the subprocess:
```bash
CUDA_VISIBLE_DEVICES=0,2 NCCL_P2P_LEVEL=NVL \
  vllm serve <model> --tensor-parallel-size 2 --quantization fp8 \
  --kv-cache-dtype fp8 --disable-custom-all-reduce ...
```

### Suggested fix
The daemon spawns the vLLM subprocess without propagating the launch plan's `env`
dict. Pass `plan["env"]` into the subprocess environment (e.g. `subprocess.Popen(..., env={**os.environ, **plan_env})`)
so the planned `CUDA_VISIBLE_DEVICES` / `NCCL_*` actually reach vLLM. Per-command
shell env is also dropped because the daemon, not the `llmw use` invocation, is the
parent of vLLM — the plan env is the correct source of truth to forward.

### Status: partly fixed 2026-08-08; still open for `--tp 2`
The environment hand-off below is fixed. What is not: with `--tp 2` given explicitly, the planner sets `NCCL_P2P_LEVEL=NVL` but not `CUDA_VISIBLE_DEVICES`, so vLLM takes the first two cards. Without `--tp`, the NVLink pair is chosen and pinned. The numbers in the table above come from one run whose raw output was not kept; treat them as indicative.
Both launch paths now pass the plan env to the subprocess:
- daemon `/serve` → `backends/vllm.py::start(env_extra=launch.env)` (daemon.py:161)
- local CLI `cmd_use` → same `env_extra=launch.env` (cli.py:504)
- `build_subprocess_env(extra=...)` (env.py:27) merges `CUDA_VISIBLE_DEVICES` /
  `NCCL_P2P_LEVEL` / `PYTORCH_ALLOC_CONF` from the plan into the spawned env.

Dry-run on this rig confirms the plan: NVLink pairs (0,2)+(1,3) detected,
`CUDA_VISIBLE_DEVICES=0,2` for a one-pair model, `0,2,1,3` for a two-pair
(PP=2/TP=2) model.

### Related addition 2026-08-08 — TP divisibility guard (club-3090 MULTI_CARD.md)
`autoconfig.plan()` now clamps TP to family-valid values for Qwen3.6 (
`qwen3_5`) and Qwen3-Next (`qwen3_next`): valid TP = 1, 2, 4, 5, 8, 10
(80 attn heads / 5 KV heads; TP 3/6/7/9 hard-fail in vLLM at boot). A user
`--tp 3` now warns and clamps to 2 — vLLM no longer errors after the fact.

## 2026-08-13 — llama.cpp engine (TQ3_4S) findings
- 4 slots x 32K ctx = compute-buffer OOM crash risk on 91GB model (96GB VRAM). Always -np 1.
- 1M context not practical on 4x3090/96GB + 91GB RAM: needs card's CPU-MoE route (128GB RAM).
- TQ3_4S tensors load ONLY in turbo-tan/llama.cpp-tq3 fork (stock llama.cpp + llama-cpp-python reject).
- ulimit -l unlimited requires root; irrelevant for full-GPU offload (no mlock needed).

## 2026-08-13 — TUI segment 0 (`/catalog` gains `downloaded`)
`GET /catalog` now composes `downloaded` per entry from `catalog.is_downloaded()`
(daemon-side, not stored on `ModelEntry` — `to_dict()` is also the on-disk
`catalog.json` format, so a disk-state boolean would be cached and go stale).

Still open: `windows/llmw.ps1:234` derives its own `$isDl` from `local_path`,
which `refresh_entry` sets whenever the directory merely exists — so an aborted
pull is reported as downloaded. Switch that client to the new `downloaded`
field. Different client, different release; not fixed here.

Confirmed on this rig: the daemon is **unit-managed** (`llmw-daemon.service`
active, no `data/run/daemon.pid`). `llmw down`'s pidfile branch therefore could
never address it — it printed "no daemon" for a live daemon. `cli.shutdown_daemon()`
now detects this case and refuses with instructions instead. `KillMode=process`
means a daemon restart leaves the served model running (verified: llama.cpp
DeepSeek survived `systemctl --user restart llmw-daemon.service`).

## 2026-08-13 — `llmw tui` shipped (segments 0-6)

Behaviour that is deliberate, not a bug:
- `q` and `Q` do **not** exit if `/stop` fails. The served model is spawned
  `start_new_session=True`, so it outlives the daemon; exiting on a failed stop
  strands its VRAM with no API left to free it.
- The TUI refuses to deploy a repo whose `downloaded` is False. `/serve` on an
  absent repo silently enters a multi-hour download inside the request handler.
- No preempt path, in any form. `preempt()` stops the display-manager, which
  kills the terminal hosting the TUI *after* writing its state file and with
  nobody left to restore it; recovery needs SSH from another machine. The TUI
  reports contention and prints `llmw use --preempt <repo>` to run from a text
  console instead.

Live findings during the build:
- **Baseline capture had to be deferred.** NVML does not list a compute process
  the instant it has allocated: for a few seconds after a deploy, `/gpu` reports
  the VRAM as used but attributes it to no pid. A baseline captured in that
  window subtracts nothing and lands ~23 GB high, which makes the QUIT verify
  pass unconditionally. Observed live (baseline 23,613 MB on the GPU a fresh
  model had loaded onto); the app now waits for the pid to appear before
  capturing. Correct behaviour re-verified live: baseline ≈460 MB per card
  against ~24 GB used, i.e. the CUDA-context residue only.
- Three Textual name collisions cost real debugging time: `App.workers`
  (WorkerManager), `App._logger` (backs `MessagePump.log`), and `on_exception`
  (not a hook at all — `App._handle_exception` is). All three are pinned by
  tests so a Textual upgrade fails loudly rather than silently.

## Open: restarting the daemon stops a model that is still loading
`recover.reconcile_on_startup()` keeps a model only when `/health` answers. A model that is alive but still loading weights is sent SIGTERM and its state is cleared. Wait until the model answers before restarting the daemon. No test covers this file yet.
