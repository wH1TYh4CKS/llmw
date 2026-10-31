# Windows companion for `llmw`

A single PowerShell script (`llmw.ps1`) that drives the Linux server over LAN.
No vLLM/torch on the Windows side — just HTTP.

## One-time setup

1. Copy `llmw.ps1` somewhere on the Windows machine, e.g. `C:\Tools\llmw.ps1`.

2. Add an alias to your PowerShell `$PROFILE`:
   ```powershell
   Set-Alias llmw "C:\Tools\llmw.ps1"
   ```

3. On the Linux server, read the API token:
   ```bash
   llmw token show
   ```

4. On Windows, create `%USERPROFILE%\.llmw\config.json`:
   ```json
   {
     "server": "http://192.168.1.10",
     "admin_port": 8001,
     "vllm_port": 8000,
     "token": "sk-llmw-XXXXXXXXXXXXXXXXXXXXXXXXX"
   }
   ```

## Daily use

```powershell
llmw status                                # what's running on the Linux box
llmw list                                  # known models
llmw plan Qwen/Qwen2.5-Coder-32B-Instruct-AWQ
llmw pull Qwen/Qwen2.5-Coder-32B-Instruct-AWQ
llmw use  Qwen/Qwen2.5-Coder-32B-Instruct-AWQ   # swap the active model
llmw chat "explain CAP in two sentences"   # smoke test from PS

# Set OpenAI env vars for Cursor / aider / Continue / OpenAI SDK
llmw env                                    # prints PowerShell-style exports
llmw env --bash                             # bash-style, for WSL
```

After `llmw env`, paste the two `$env:OPENAI_BASE_URL = ...` lines into your shell (or set them permanently via `setx`). Then any OpenAI-compatible tool on Windows hits the Linux vLLM server transparently.

## Agent integration patterns

- **Cursor**: Settings → Models → Override OpenAI Base URL → `http://192.168.1.10:8000/v1`, paste the token as the API key. Use the model name shown in `llmw status` (e.g. `Qwen/Qwen2.5-Coder-32B-Instruct-AWQ`).
- **aider**: `aider --openai-api-base http://192.168.1.10:8000/v1 --openai-api-key sk-llmw-... --model openai/<served-model-name>`
- **Continue.dev (VS Code)**: in `config.json` add a provider with `"apiBase": "http://192.168.1.10:8000/v1"`, the bearer token, and `"model": "<served-model-name>"`.

## What this script is NOT

It is intentionally not an inference client (use the OpenAI SDK / Cursor / aider for that). It only drives the admin daemon — what model is loaded, what's downloaded, what hardware is available. The actual `chat` command is a one-line probe for testing.
