# Role-driven local model tools

`llmw-edit` and `llmw-review` no longer care which model happens to be loaded.
They ask for a **role**, and `llmw_roles.py` serves the model that role names —
swapping out whatever is running first.

## Config

TOML, nearest-first: `.llmw.toml` walking up from the working directory, then
`~/.config/llmw/roles.toml`. A project file overrides the global one **role by
role** — a repo can redirect `review` without restating `edit`.

```toml
[roles.review]
model = "unsloth/Laguna-S-2.1-GGUF"
think = true          # false sends chat_template_kwargs to skip deliberation
temperature = 0.0
max_tokens = 8000
seed = 0
passes = 3            # review only: sweeps to union
launch = ["--ctx", "16384"]   # extra args for `llmw use`
```

Configured roles: `edit`, `review`, `ask`. Add your own — anything the tools can
resolve by name.

## Use

```bash
llmw-edit -f src/thing.py -p "add a --dry-run flag"     # serves the edit model
git diff | llmw-review --diff -                          # serves the review model
llmw-review -f a.py --passes 3                           # union of 3 sweeps
llmw-edit --show-role                                    # what would run here
llmw-edit --no-swap ...                                  # fail instead of swapping
llmw-edit --model <repo> ...                             # bypass roles entirely
```

## Why the defaults are what they are

From `~/coding-bakeoff/FAIR-RESULTS.md`, measured on equalised serving:

- **edit → Qwen3.8-27B, thinking off.** Only model to produce a clean,
  importable, requirement-complete patch (7/7) on a real task. Its thinking arm
  burned 14000 tokens and returned an empty answer.
- **review → Laguna-S-2.1, thinking on.** Best reviewer measured: 7/7 planted
  defects, zero false positives. Thinking off drops it to 5/7.

Qwen's launch line is pinned because bare `llmw use` autoconfigures TP=2/PP=2
for it, which is broken on this rig, and 16384 only fits at
`gpu-memory-utilization 0.96`.

## Two things to know

**A swap costs 40-90s** and stops whatever was serving. Batch your calls per
role rather than alternating.

**One review sweep is a sample, not a verdict.** The same file, same seed, same
temperature returned 5/7, 6/7 and 6/7 of the planted defects on consecutive
runs — Laguna's template engages thinking non-deterministically (413 vs 4167
tokens). That is why `--passes` exists and why findings print with an agreement
count like `[3/3]`. Trust the unanimous ones first.
