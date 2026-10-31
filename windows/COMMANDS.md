# llmw — Windows PowerShell Reference

Companion to Linux-side `../COMMANDS.md`. Windows side is just a thin HTTP driver — no torch/vLLM here.

Linux server defaults: `http://192.168.1.10:8001` (admin) + `http://192.168.1.10:8000` (vLLM).

---

## One-time setup

### 1. Script location + alias
```powershell
# Place script at C:\Tools\llmw.ps1, then:
if (!(Test-Path $PROFILE)) { New-Item -Type File -Path $PROFILE -Force }
if (-not (Select-String -Path $PROFILE -Pattern 'llmw\.ps1' -Quiet)) {
    Add-Content $PROFILE "`nSet-Alias llmw `"C:\Tools\llmw.ps1`""
}
. $PROFILE                                                # reload (one-time, not in profile!)
Get-Alias llmw                                            # verify
```

⚠ Never put `. $PROFILE` *inside* `$PROFILE` — causes call-depth overflow.

### 2. Execution policy
```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

### 3. Config file `%USERPROFILE%\.llmw\config.json`
```powershell
New-Item -ItemType Directory -Force -Path "$env:USERPROFILE\.llmw" | Out-Null

$path = "$env:USERPROFILE\.llmw\config.json"
$json = '{"server":"http://192.168.1.10","admin_port":8001,"vllm_port":8000,"token":"sk-llmw-XXXX"}'
[IO.File]::WriteAllText($path, $json)
Get-Content $path
```

Get the token from the Linux box: `llmw token show`.

---

## Daily commands

| Task | Command |
|---|---|
| Server state | `llmw status` |
| Hardware | `llmw hw` |
| Live GPU monitor (util/temp/power) | `llmw monitor` |
| One-shot snapshot | `llmw monitor --once` |
| Search HF | `llmw search "qwen coder" --limit 10 --quant awq` |
| Local catalog | `llmw list` |
| Preview launch | `llmw plan <repo>` |
| Download | `llmw pull <repo>` |
| Swap active model | `llmw use <repo>` |
| Swap with preset | `llmw use <repo> --preset code` |
| Swap without auto tool-call parser | `llmw use <repo> --no-tool-calls` |
| Override KV dtype | `llmw use <repo> --kv-cache-dtype fp16` |
| Stop vLLM | `llmw stop` |
| Smoke chat | `llmw chat "say hi"` |
| Print env exports (PS) | `llmw env` |
| Print env exports (bash, for WSL) | `llmw env --bash` |

### Search flags
```powershell
llmw search llama-3.3 --quant awq --limit 15
llmw search "qwen coder" --fit                 # only models that fit on the server's GPUs
llmw search mixtral --fit --quant fp8          # MoE + fit + quant filter
llmw search deepseek --sort lastModified
llmw search bartowski --include-gguf           # vLLM ignores GGUF; reference only
llmw search llama --no-enrich                  # skip size lookup (10x faster)
llmw search qwen-coder --json
```

Output columns: `repo | dl | size | quant | moe | fit | gated`.
- `size` = sum of `.safetensors` files (VRAM weight estimate)
- `moe` = MoE architecture detected from tags or name (`A3B`, `mixtral`, `moe`)
- `fit` = fits server's `total_vram × 0.85` budget
- First line shows VRAM budget so you know the threshold.

---

## Editor wiring on Windows

### Persistent env vars
```powershell
setx OPENAI_BASE_URL "http://192.168.1.10:8000/v1"
setx OPENAI_API_KEY  "sk-llmw-XXXX"
# Open a NEW shell after setx — current one won't see them.
```

### Per-session
```powershell
$env:OPENAI_BASE_URL = 'http://192.168.1.10:8000/v1'
$env:OPENAI_API_KEY  = 'sk-llmw-XXXX'
```

### Cursor
Settings → Models → Override OpenAI Base URL → `http://192.168.1.10:8000/v1`. Paste token as API key. Model = exact name shown in `llmw status` (e.g. `Qwen/Qwen2.5-Coder-32B-Instruct-AWQ`).

### aider (WSL or pip-installed)
```powershell
aider --openai-api-base http://192.168.1.10:8000/v1 `
      --openai-api-key sk-llmw-XXXX `
      --model openai/<served-model-name>
```

### Continue.dev (VS Code)
Add provider in `config.json`:
```json
{
  "apiBase": "http://192.168.1.10:8000/v1",
  "apiKey": "sk-llmw-XXXX",
  "model": "<served-model-name>"
}
```

---

## Debugging

### `Missing config.json` error
```powershell
Test-Path "$env:USERPROFILE\.llmw\config.json"            # must be True
Get-Content "$env:USERPROFILE\.llmw\config.json"          # must be valid JSON
```
If file contains PowerShell code instead of JSON → rewrite using the `[IO.File]::WriteAllText` form above (NOT heredocs — they fail when pasted with indentation).

### `ConvertFrom-Json : Invalid JSON primitive`
The config file is malformed. Nuke + rewrite:
```powershell
Remove-Item "$env:USERPROFILE\.llmw\config.json" -Force
$json = '{"server":"http://192.168.1.10","admin_port":8001,"vllm_port":8000,"token":"sk-llmw-XXXX"}'
[IO.File]::WriteAllText("$env:USERPROFILE\.llmw\config.json", $json)
```

### `call depth overflow` on shell startup
`$PROFILE` contains `. $PROFILE` (self-source). Fix:
```powershell
notepad $PROFILE
# remove any '. $PROFILE' line; save; open new PS window.
```

### Can't reach server (timeout / `Unable to connect`)
```powershell
Test-NetConnection 192.168.1.10 -Port 8001                  # admin reachable?
Test-NetConnection 192.168.1.10 -Port 8000                  # vLLM reachable?
ping 192.168.1.10
```
If admin port unreachable: daemon down or firewall. SSH to Linux box → `llmw status` / `llmw daemon --detach`.

### `401 invalid bearer token`
Token mismatch. Refresh:
```powershell
# On Linux:  llmw token show
# Then on Windows, update config:
$cfg = Get-Content "$env:USERPROFILE\.llmw\config.json" | ConvertFrom-Json
$cfg.token = "sk-llmw-NEW"
$cfg | ConvertTo-Json | Set-Content "$env:USERPROFILE\.llmw\config.json"
```

### `chat` says "No model is running"
```powershell
llmw status                                               # running:false?
llmw use <repo>                                           # spin one up (Linux pulls + serves)
```

### Verify raw HTTP path (bypass alias)
```powershell
$tok = (Get-Content "$env:USERPROFILE\.llmw\config.json" | ConvertFrom-Json).token
Invoke-RestMethod -Uri "http://192.168.1.10:8001/status" `
    -Headers @{ Authorization = "Bearer $tok" } | ConvertTo-Json
```

### Alias not found in new shell
Profile didn't load. Check:
```powershell
$PROFILE                                                  # path to profile
Test-Path $PROFILE                                        # exists?
Get-Content $PROFILE                                      # has Set-Alias line?
. $PROFILE                                                # source it manually
```

### Stale alias / multiple llmw on PATH
```powershell
Get-Command llmw -All                                     # all matches
Get-Alias llmw                                            # alias target
```

---

## Quick `curl.exe` smoke (no alias needed)

```powershell
$tok = "sk-llmw-XXXX"
curl.exe -s -H "Authorization: Bearer $tok" http://192.168.1.10:8001/status
curl.exe -s -H "Authorization: Bearer $tok" "http://192.168.1.10:8001/search?q=qwen-coder&limit=3"
curl.exe -s -H "Authorization: Bearer $tok" http://192.168.1.10:8000/v1/models
```

Use `curl.exe` (not `curl`) because `curl` in PowerShell is an alias for `Invoke-WebRequest` with different flag syntax.

---

## What the PS script does NOT do

- No inference client (use OpenAI SDK / Cursor / aider).
- No model file management (no local caching; all weights live on Linux).
- No GPU access (server's GPUs only).
- No TLS — bearer token over plain HTTP. Use VPN / firewall if subnet has untrusted devices.
