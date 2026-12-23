# llmw.ps1 — Windows companion for the Linux llmw server.
#
# Talks to the admin daemon on the Linux side (default http://<server-ip>:8001)
# to swap/list/inspect models. For actual inference, point any OpenAI SDK at
# http://<server-ip>:8000/v1 with the same bearer token.
#
# Setup (one-time):
#   1. Save this file somewhere, e.g. C:\Tools\llmw.ps1
#   2. Add to your PowerShell $PROFILE:
#        Set-Alias llmw "C:\Tools\llmw.ps1"
#   3. On the Linux server run `llmw token show` and put the value into
#      %USERPROFILE%\.llmw\config.json:
#        { "server": "http://<server-ip>", "admin_port": 8001,
#          "vllm_port": 8000, "token": "sk-llmw-..." }
#
# Usage:
#   llmw status
#   llmw list
#   llmw plan <repo>
#   llmw pull <repo>
#   llmw use  <repo>            # swap the active model
#   llmw stop
#   llmw env                    # print PowerShell commands to set OPENAI_BASE_URL/KEY
#   llmw env --bash             # same but as bash exports (for WSL)
#   llmw chat "hello"           # quick non-streaming probe

param(
    [Parameter(Position = 0)] [string]$Command,
    [Parameter(Position = 1, ValueFromRemainingArguments = $true)] [string[]]$Rest
)

$ErrorActionPreference = "Stop"
$ConfigPath = Join-Path $env:USERPROFILE ".llmw\config.json"

function Read-Config {
    if (-not (Test-Path $ConfigPath)) {
        Write-Error "Missing $ConfigPath. Create it with server/admin_port/vllm_port/token."
    }
    return Get-Content $ConfigPath -Raw | ConvertFrom-Json
}

function Admin-Url($cfg, $path) {
    return "$($cfg.server):$($cfg.admin_port)$path"
}

function Vllm-Url($cfg, $path) {
    return "$($cfg.server):$($cfg.vllm_port)$path"
}

function Auth-Headers($cfg) {
    return @{ "Authorization" = "Bearer $($cfg.token)" }
}

function Call-Admin {
    param($cfg, $method, $path, $body)
    $args = @{
        Method  = $method
        Uri     = (Admin-Url $cfg $path)
        Headers = (Auth-Headers $cfg)
    }
    if ($body) {
        $args.Body        = ($body | ConvertTo-Json -Depth 8)
        $args.ContentType = "application/json"
    }
    try {
        return Invoke-RestMethod @args
    } catch {
        $isConnRefused = $false
        if ($_.Exception -is [System.Net.WebException]) {
            if ($null -eq $_.Exception.Response) { $isConnRefused = $true }
        } elseif ($_.Exception.InnerException -and $_.Exception.InnerException.Message -match "actively refused|could not be resolved|Unable to connect") {
            $isConnRefused = $true
        }
        if ($isConnRefused) {
            $host = $cfg.server -replace '^https?://',''
            Write-Error @"
Cannot reach llmw admin daemon at $($cfg.server):$($cfg.admin_port).

On the Linux server, check:
  systemctl --user status llmw-daemon
  systemctl --user start  llmw-daemon
  llmw doctor

First-time setup on the server:
  ssh user@$host 'llmw service install'
"@
        } else {
            throw
        }
    }
}

switch ($Command) {
    "status" {
        $cfg = Read-Config
        Call-Admin $cfg "GET" "/status" $null | ConvertTo-Json -Depth 8
    }
    "hw" {
        $cfg = Read-Config
        Call-Admin $cfg "GET" "/hw" $null | ConvertTo-Json -Depth 8
    }
    "monitor" {
        $cfg = Read-Config
        $interval = 2
        $once = $false
        for ($i = 0; $i -lt $Rest.Length; $i++) {
            switch ($Rest[$i]) {
                "--interval" { $interval = [double]$Rest[++$i] }
                "--once"     { $once = $true }
            }
        }
        $script:prevMetrics = $null
        # Physical-card labels by GPU index (PCI bus order, stable).
        # 0=ROG Strix PCIEX16_1, 1=Zotac M.2_1, 2=ROG Strix PCIEX16_2, 3=Zotac PCIEX16(G4).
        $GpuLabels = @{ 0 = "ROG PCIe1"; 1 = "Zotac M.2"; 2 = "ROG PCIe2"; 3 = "Zotac PCIe3" }
        function Format-Bar($pct, $w = 20) {
            $pct = [Math]::Max(0, [Math]::Min(100, [int]$pct))
            $fill = [int]($w * $pct / 100)
            return ("#" * $fill) + ("." * ($w - $fill))
        }
        function Color-For($v, $warn, $crit) {
            if ($v -ge $crit) { return "Red" }
            if ($v -ge $warn) { return "Yellow" }
            return "Green"
        }
        function Render-Once {
            $snap = Call-Admin $cfg "GET" "/gpu" $null
            $status = $null
            try { $status = Call-Admin $cfg "GET" "/status" $null } catch {}
            if (-not $once) { Clear-Host }
            $ts = Get-Date -Format "HH:mm:ss"
            Write-Host "=== llmw monitor  [$ts]   (Ctrl-C to exit) ===" -ForegroundColor Cyan
            if ($status -and $status.running) {
                $up = [int]$status.uptime_s
                $healthy = if ($status.healthy) { "OK" } else { "?" }
                Write-Host ("vLLM: {0}  pid={1}  up={2}m{3}s  healthy={4}" -f $status.repo, $status.pid, [int]($up/60), ($up%60), $healthy)
            } elseif ($status) {
                Write-Host "vLLM: not running" -ForegroundColor DarkGray
            }
            Write-Host ""
            "{0,-4} {1,-22} {2,-30} {3,-22} {4,-8} {5,-14} {6,-14}" -f "GPU","name","util","VRAM","temp","power","clocks SM/MEM"
            foreach ($g in $snap.gpus) {
                $util = [int]$g.gpu_util_pct
                $vu = [double]$g.vram_used_gb
                $vt = [double]$g.vram_total_gb
                $vp = if ($vt -gt 0) { ($vu / $vt) * 100 } else { 0 }
                $temp = [int]$g.temp_c
                $pw = if ($g.power_w) { $g.power_w } else { 0 }
                $pl = if ($g.power_limit_w) { $g.power_limit_w } else { 0 }
                $name = $GpuLabels[[int]$g.index]
                if (-not $name) {
                    $name = ($g.name -replace "NVIDIA GeForce ", "")
                    if ($name.Length -gt 21) { $name = $name.Substring(0, 21) }
                }

                $utilStr = "{0} {1,3}%" -f (Format-Bar $util), $util
                $vramStr = "{0,5:N1}/{1:N0}GB" -f $vu, $vt
                $tempStr = "{0}C" -f $temp
                $pwStr = if ($pl) { "{0,3:N0}/{1:N0}W" -f $pw, $pl } else { "-" }
                $clkStr = "{0}/{1}" -f $g.sm_mhz, $g.mem_mhz

                Write-Host ("#{0,-3} {1,-22} " -f $g.index, $name) -NoNewline
                Write-Host ("{0,-30} " -f $utilStr) -ForegroundColor (Color-For $util 70 95) -NoNewline
                Write-Host ("{0,-22} " -f $vramStr) -ForegroundColor (Color-For $vp 85 95) -NoNewline
                Write-Host ("{0,-8} " -f $tempStr) -ForegroundColor (Color-For $temp 75 85) -NoNewline
                Write-Host ("{0,-14} {1,-14}" -f $pwStr, $clkStr)
            }
            $metrics = $null
            try { $metrics = Call-Admin $cfg "GET" "/vllm/metrics" $null } catch {}
            if ($metrics -and $metrics.available) {
                Write-Host ""
                Write-Host "=== vLLM benchmark ===" -ForegroundColor Cyan
                $kv = [double]$metrics.kv_cache_pct
                $kvBar = Format-Bar $kv
                $running = $metrics.running
                $waiting = $metrics.waiting
                $reqTotal = $metrics.requests_total
                $promptTot = $metrics.prompt_tokens_total
                $genTot = $metrics.generation_tokens_total
                $cached = $metrics.prompt_tokens_cached
                $hit = if ($promptTot) { ($cached / $promptTot) * 100 } else { 0 }
                $promptTps = 0; $genTps = 0
                if ($script:prevMetrics -and $script:prevMetrics.available) {
                    $dt = $metrics.ts - $script:prevMetrics.ts
                    if ($dt -gt 0) {
                        $promptTps = [Math]::Max(0, ($promptTot - $script:prevMetrics.prompt_tokens_total) / $dt)
                        $genTps    = [Math]::Max(0, ($genTot    - $script:prevMetrics.generation_tokens_total) / $dt)
                    }
                }
                Write-Host ("queue:        running={0}  waiting={1}  total_served={2}" -f $running, $waiting, $reqTotal) -ForegroundColor (Color-For $running 1 4)
                Write-Host ("KV cache:     {0} {1,4:N1}%" -f $kvBar, $kv) -ForegroundColor (Color-For $kv 70 90)
                Write-Host ("throughput:   prompt={0,7:N1} tok/s   gen={1,7:N1} tok/s   (since last refresh)" -f $promptTps, $genTps)
                Write-Host ("totals:       prompt={0}  gen={1}  cached={2} ({3:N1}% hit)" -f $promptTot, $genTot, $cached, $hit)
                if ($metrics.ttft_avg_s) {
                    $ttftMs = $metrics.ttft_avg_s * 1000
                    $tpotMs = if ($metrics.tpot_avg_s) { $metrics.tpot_avg_s * 1000 } else { 0 }
                    $perReqTps = if ($metrics.tpot_avg_s) { 1 / $metrics.tpot_avg_s } else { 0 }
                    $e2e = if ($metrics.e2e_latency_avg_s) { $metrics.e2e_latency_avg_s } else { 0 }
                    Write-Host ("latency avg:  TTFT={0,6:N0} ms   TPOT={1,5:N1} ms ({2,5:N1} tok/s/req)   e2e={3,5:N2}s" -f $ttftMs, $tpotMs, $perReqTps, $e2e)
                }
                $script:prevMetrics = $metrics
            }
            $procs = @()
            foreach ($g in $snap.gpus) {
                foreach ($p in $g.procs) { $procs += [PSCustomObject]@{ gpu=$g.index; pid=$p.pid; vram_mb=$p.vram_mb } }
            }
            if ($procs.Count) {
                Write-Host ""
                Write-Host "processes:" -ForegroundColor DarkGray
                foreach ($p in $procs) {
                    Write-Host ("  GPU#{0}  pid={1,-8} vram={2:N0} MB" -f $p.gpu, $p.pid, $p.vram_mb)
                }
            }
        }
        if ($once) { Render-Once } else {
            try {
                while ($true) {
                    Render-Once
                    Start-Sleep -Seconds $interval
                }
            } catch [System.Management.Automation.PipelineStoppedException] {}
        }
    }
    "list" {
        $cfg = Read-Config
        $r = Call-Admin $cfg "GET" "/catalog" $null
        $status = $null
        try { $status = Call-Admin $cfg "GET" "/status" $null } catch {}
        $active = if ($status -and $status.repo) { $status.repo } else { "" }

        $rows = @()
        foreach ($m in $r.models) {
            $isActive = ($m.repo -eq $active)
            $isDl = $m.local_path -and (Test-Path -ErrorAction SilentlyContinue ($m.local_path -replace '^/.*',('\\' + ($cfg.server -replace '^https?://','') + '\llm_share\models'))) # best-effort; server says definitive
            $rows += [PSCustomObject]@{
                repo   = $m.repo
                size   = if ($m.size_gb) { "{0:N1}GB" -f $m.size_gb } else { "?" }
                quant  = if ($m.quantization) { $m.quantization } else { "fp16" }
                state  = if ($isActive) { "ACTIVE" } else { "catalog" }
                last   = if ($m.last_used_at) { $m.last_used_at.Substring(0, [Math]::Min(10, $m.last_used_at.Length)) } else { "" }
                active = $isActive
            }
        }
        $rows = $rows | Sort-Object @{Expression="active";Descending=$true}, repo
        "{0,2} {1,-58} {2,9} {3,-10} {4,-10} {5}" -f "", "repo", "size", "quant", "state", "last used"
        foreach ($r2 in $rows) {
            $marker = if ($r2.active) { ">>" } else { "  " }
            "{0} {1,-58} {2,9} {3,-10} {4,-10} {5}" -f $marker, $r2.repo, $r2.size, $r2.quant, $r2.state, $r2.last
        }
        Write-Host ""
        if ($active) {
            Write-Host "  ACTIVE: $active"
        } else {
            Write-Host '  (no model loaded - run: llmw use REPO)'
        }
    }
    "search" {
        if (-not $Rest) { Write-Error "usage: llmw search <query> [--limit N] [--quant awq|gptq|fp8|int4|int8|fp16|nvfp4|mxfp4|autoround|bnb] [--include-gguf] [--include-incompatible] [--fit] [--no-enrich] [--json]" }
        $cfg = Read-Config
        $query = $Rest[0]
        $limit = 20
        $sort = "downloads"
        $quant = $null
        $includeGguf = $false
        $includeIncompat = $false
        $fit = $false
        $noEnrich = $false
        $asJson = $false
        for ($i = 1; $i -lt $Rest.Length; $i++) {
            switch ($Rest[$i]) {
                "--limit"                 { $limit = [int]$Rest[++$i] }
                "--sort"                  { $sort = $Rest[++$i] }
                "--quant"                 { $quant = $Rest[++$i] }
                "--include-gguf"          { $includeGguf = $true }
                "--include-incompatible"  { $includeIncompat = $true }
                "--fit"                   { $fit = $true }
                "--no-enrich"             { $noEnrich = $true }
                "--json"                  { $asJson = $true }
            }
        }
        $qs = "q=$([uri]::EscapeDataString($query))&limit=$limit&sort=$sort"
        $qs += "&include_gguf=$($includeGguf.ToString().ToLower())"
        $qs += "&include_incompatible=$($includeIncompat.ToString().ToLower())"
        $qs += "&fit=$($fit.ToString().ToLower())"
        $qs += "&no_enrich=$($noEnrich.ToString().ToLower())"
        if ($quant) { $qs += "&quant=$quant" }
        $r = Call-Admin $cfg "GET" "/search?$qs" $null
        if ($asJson) {
            $r | ConvertTo-Json -Depth 8
        } else {
            if ($r.hw_budget_gb -and $r.hw_total_vram_gb) {
                $pct = [int](($r.hw_budget_gb / $r.hw_total_vram_gb) * 100)
                "# server VRAM budget: {0:N1} GB ({1}% of {2:N1} GB total)" -f $r.hw_budget_gb, $pct, $r.hw_total_vram_gb
            }
            $drops = $r.compat_meta.filtered_incompatible
            if ($drops -and -not $includeIncompat) {
                $total = 0
                $drops.PSObject.Properties | ForEach-Object { $total += $_.Value }
                if ($total -gt 0) {
                    "# filtered {0} incompatible result(s):" -f $total
                    $drops.PSObject.Properties | Sort-Object Value -Descending | ForEach-Object {
                        "#   - {0}x {1}" -f $_.Value, $_.Name
                    }
                    "# use --include-incompatible to see them"
                }
            }
            "{0,-58} {1,9} {2,8} {3,-10} {4,-4} {5,-4} {6,-5}" -f "repo", "dl", "size", "quant", "moe", "fit", "gated"
            foreach ($m in $r.results) {
                $size = if ($m.size_gb) { "{0:N1}GB" -f $m.size_gb } else { "?" }
                $fits = if ($m.fits -eq $true) { "yes" } elseif ($m.fits -eq $false) { "no" } else { "?" }
                $moe  = if ($m.moe) { "yes" } else { "no" }
                $gtd  = if ($m.gated) { "yes" } else { "no" }
                "{0,-58} {1,9} {2,8} {3,-10} {4,-4} {5,-4} {6,-5}" -f $m.repo, $m.downloads, $size, $m.quant, $moe, $fits, $gtd
            }
        }
    }
    "plan" {
        if (-not $Rest) { Write-Error "usage: llmw plan <repo>" }
        $cfg = Read-Config
        Call-Admin $cfg "GET" "/plan?repo=$([uri]::EscapeDataString($Rest[0]))" $null | ConvertTo-Json -Depth 8
    }
    "pull" {
        if (-not $Rest) { Write-Error "usage: llmw pull <repo>" }
        $cfg = Read-Config
        Call-Admin $cfg "POST" "/catalog/pull" @{ repo = $Rest[0] } | ConvertTo-Json -Depth 8
    }
    "use" {
        if (-not $Rest) { Write-Error "usage: llmw use <repo> [--preset general|code|multi] [--no-tool-calls] [--kv-cache-dtype X] [--tp N] [--pp N] [--max-num-seqs N] [--custom-all-reduce] [--max-model-len N] [--quiet]" }
        $cfg = Read-Config
        $repo = $Rest[0]
        $overrides = @{}
        $quiet = $false
        for ($i = 1; $i -lt $Rest.Length; $i++) {
            switch ($Rest[$i]) {
                "--preset"            { $overrides.preset = $Rest[++$i] }
                "--no-tool-calls"     { $overrides.disable_tool_calls = $true }
                "--kv-cache-dtype"    { $overrides.kv_cache_dtype = $Rest[++$i] }
                "--tp"                { $overrides.tensor_parallel_size = [int]$Rest[++$i] }
                "--pp"                { $overrides.pipeline_parallel_size = [int]$Rest[++$i] }
                "--max-num-seqs"      { $overrides.max_num_seqs = [int]$Rest[++$i] }
                "--custom-all-reduce" { $overrides.custom_all_reduce = $true }
                "--max-model-len"     { $overrides.max_model_len = [int]$Rest[++$i] }
                "--quiet"             { $quiet = $true }
            }
        }
        $body = @{ repo = $repo; overrides = $overrides; wait = $true; timeout_s = 1800 }

        if ($quiet) {
            Call-Admin $cfg "POST" "/serve" $body | ConvertTo-Json -Depth 8
            break
        }

        $serveUrl = Admin-Url $cfg "/serve"
        $tok = $cfg.token
        $job = Start-Job -ScriptBlock {
            param($u, $t, $b)
            Invoke-RestMethod -Method POST -Uri $u -Headers @{Authorization = "Bearer $t"} `
                -ContentType "application/json" -Body $b -TimeoutSec 1800
        } -ArgumentList $serveUrl, $tok, ($body | ConvertTo-Json -Depth 8)

        $start = Get-Date
        $lastLine = ""
        $lastSize = 0.0
        Write-Host "starting $repo (this may take a while if downloading)..."
        while ($job.State -eq "Running") {
            Start-Sleep -Seconds 3
            $elapsed = (Get-Date) - $start
            try {
                $prog = Call-Admin $cfg "GET" ("/progress?repo=" + [uri]::EscapeDataString($repo)) $null
                $logs = Call-Admin $cfg "GET" "/logs/tail?which=daemon&lines=5" $null
                $rate = if ($elapsed.TotalSeconds -gt 0) { ($prog.size_gb - $lastSize) / 3.0 } else { 0 }
                $lastSize = $prog.size_gb
                $tail = ($logs.lines | Select-Object -Last 1)
                if ($tail) { $lastLine = $tail }
                $msg = ("[{0:hh\:mm\:ss}] {1:N1} GB on disk ({2:N1} MB/s)  | {3}" -f $elapsed, $prog.size_gb, ($rate * 1024), $lastLine)
                Write-Host -NoNewline ("`r" + $msg.Substring(0, [Math]::Min($msg.Length, 150)).PadRight(150))
            } catch {
                Write-Host -NoNewline ("`r[{0:hh\:mm\:ss}] waiting..." -f $elapsed)
            }
        }
        Write-Host ""
        $result = Receive-Job $job -ErrorAction Continue
        Remove-Job $job -Force
        if ($result) { $result | ConvertTo-Json -Depth 8 }
    }
    "stop" {
        $cfg = Read-Config
        Call-Admin $cfg "POST" "/stop" @{} | ConvertTo-Json -Depth 8
    }
    "env" {
        $cfg = Read-Config
        $base = Vllm-Url $cfg "/v1"
        if ($Rest -contains "--bash") {
            "export OPENAI_BASE_URL=$base"
            "export OPENAI_API_KEY=$($cfg.token)"
        } else {
            "`$env:OPENAI_BASE_URL = '$base'"
            "`$env:OPENAI_API_KEY  = '$($cfg.token)'"
            ""
            "# To persist for this session, paste those two lines into your shell."
        }
    }
    "update" {
        $cfg = Read-Config
        $scriptPath = $MyInvocation.MyCommand.Path
        if (-not $scriptPath) { $scriptPath = (Get-Alias llmw -ea 0).Definition }
        if (-not $scriptPath) { Write-Error "Cannot determine current script path. Run from C:\Tools\llmw.ps1." }
        $dir = Split-Path -Parent $scriptPath
        $backup = "$scriptPath.bak"
        Copy-Item -Force $scriptPath $backup
        $files = @("llmw.ps1", "COMMANDS.md", "README.md")
        foreach ($f in $files) {
            $url = Admin-Url $cfg "/client/$f"
            $dst = Join-Path $dir $f
            try {
                Invoke-WebRequest -Uri $url -Headers (Auth-Headers $cfg) -OutFile $dst -UseBasicParsing
                Write-Host "updated $f -> $dst"
            } catch {
                Write-Warning "skip $f -- $($_.Exception.Message)"
            }
        }
        Write-Host "backup: $backup"
        Write-Host "open new PowerShell window for changes to take effect"
    }
    "chat" {
        $cfg = Read-Config
        $status = Call-Admin $cfg "GET" "/status" $null
        if (-not $status -or -not $status.running) {
            Write-Error "No model is running. Try ``llmw use <repo>`` first."
        }
        if ($status.healthy -eq $false) {
            Write-Error "Model is loading (uptime $($status.uptime_s)s). Wait until ``llmw status`` reports healthy=true."
        }

        # Parse flags from $Rest. Anything not a recognized flag is the prompt.
        $maxTokens = 1024
        $temperature = 0.7
        $showThinking = $false
        $systemPrompt = $null
        $promptParts = @()
        for ($i = 0; $i -lt $Rest.Length; $i++) {
            switch ($Rest[$i]) {
                "--max-tokens"     { $maxTokens = [int]$Rest[++$i] }
                "--temperature"    { $temperature = [double]$Rest[++$i] }
                "--system"         { $systemPrompt = $Rest[++$i] }
                "--show-thinking"  { $showThinking = $true }
                default            { $promptParts += $Rest[$i] }
            }
        }
        $oneShot = $promptParts.Count -gt 0
        $vllmUrl = Vllm-Url $cfg "/v1/chat/completions"

        # Strip <think>…</think> blocks unless --show-thinking.
        function Send-Chat {
            param([array]$messages)
            $body = @{
                model       = $status.repo
                messages    = $messages
                max_tokens  = $maxTokens
                temperature = $temperature
                stream      = $true
            }
            if (-not $showThinking) {
                $body.chat_template_kwargs = @{ enable_thinking = $false }
            }
            $bodyJson = $body | ConvertTo-Json -Depth 8

            $req = [System.Net.HttpWebRequest]::Create($vllmUrl)
            $req.Method = "POST"
            $req.ContentType = "application/json"
            $req.Headers["Authorization"] = "Bearer $($cfg.token)"
            $req.Timeout = 300000
            $req.ReadWriteTimeout = 300000
            $bytes = [System.Text.Encoding]::UTF8.GetBytes($bodyJson)
            $req.ContentLength = $bytes.Length
            $reqStream = $req.GetRequestStream()
            $reqStream.Write($bytes, 0, $bytes.Length)
            $reqStream.Close()

            $resp = $req.GetResponse()
            $reader = New-Object System.IO.StreamReader($resp.GetResponseStream())
            $full = New-Object System.Text.StringBuilder
            $pending = New-Object System.Text.StringBuilder
            $seenClose = $false
            try {
                while (-not $reader.EndOfStream) {
                    $line = $reader.ReadLine()
                    if (-not $line -or -not $line.StartsWith("data: ")) { continue }
                    $payload = $line.Substring(6)
                    if ($payload.Trim() -eq "[DONE]") { break }
                    try { $obj = $payload | ConvertFrom-Json } catch { continue }
                    $delta = $obj.choices[0].delta
                    $chunk = $delta.content
                    if (-not $chunk) { continue }
                    [void]$full.Append($chunk)
                    if (-not $showThinking -and -not $seenClose) {
                        [void]$pending.Append($chunk)
                        $joined = $pending.ToString()
                        $idx = $joined.IndexOf("</think>")
                        if ($idx -ge 0) {
                            $tail = $joined.Substring($idx + 8).TrimStart("`n")
                            if ($tail) { Write-Host -NoNewline $tail }
                            $seenClose = $true
                            $pending.Clear() | Out-Null
                        } elseif ($joined.Length -gt 50000) {
                            Write-Host -NoNewline $joined
                            $seenClose = $true
                            $pending.Clear() | Out-Null
                        }
                    } else {
                        Write-Host -NoNewline $chunk
                    }
                }
                if ($pending.Length -gt 0 -and -not $seenClose) {
                    Write-Host -NoNewline ($pending.ToString())
                }
            } finally {
                $reader.Close()
                $resp.Close()
            }
            Write-Host ""
            return $full.ToString()
        }

        if ($oneShot) {
            $msgs = @()
            if ($systemPrompt) { $msgs += @{ role = "system"; content = $systemPrompt } }
            $msgs += @{ role = "user"; content = ($promptParts -join " ") }
            Send-Chat -messages $msgs | Out-Null
            break
        }

        # REPL.
        Write-Host "# llmw chat — model: $($status.repo)"
        Write-Host "# commands: /reset  /system <prompt>  /thinking  /exit"
        Write-Host ""
        $msgs = New-Object System.Collections.ArrayList
        if ($systemPrompt) { [void]$msgs.Add(@{ role = "system"; content = $systemPrompt }) }
        while ($true) {
            Write-Host -NoNewline "you> "
            $line = $Host.UI.ReadLine()
            if ($null -eq $line) { break }
            $line = $line.Trim()
            if (-not $line) { continue }
            switch -Regex ($line) {
                "^/(exit|quit)$" { return }
                "^/reset$" {
                    $sysOnly = @($msgs | Where-Object { $_.role -eq "system" })
                    $msgs.Clear() | Out-Null
                    foreach ($m in $sysOnly) { [void]$msgs.Add($m) }
                    Write-Host "(history cleared)"
                    continue
                }
                "^/thinking$" {
                    $showThinking = -not $showThinking
                    Write-Host ("(thinking traces " + $(if ($showThinking) { "shown" } else { "hidden" }) + ")")
                    continue
                }
                "^/system\s+(.*)$" {
                    $sp = $Matches[1]
                    $msgs = New-Object System.Collections.ArrayList ($msgs | Where-Object { $_.role -ne "system" })
                    [void]$msgs.Insert(0, @{ role = "system"; content = $sp })
                    Write-Host "(system prompt set)"
                    continue
                }
            }
            [void]$msgs.Add(@{ role = "user"; content = $line })
            Write-Host -NoNewline "ai> "
            try {
                $reply = Send-Chat -messages @($msgs)
                [void]$msgs.Add(@{ role = "assistant"; content = $reply })
            } catch {
                Write-Host ""
                Write-Warning "vLLM error: $($_.Exception.Message)"
                $msgs.RemoveAt($msgs.Count - 1) | Out-Null
            }
        }
    }
    default {
        Write-Host "llmw commands:"
        Write-Host "  status, hw, monitor [--once --interval N]"
        Write-Host "  list, search <query> [...], plan <repo>, pull <repo>, info <repo>"
        Write-Host "  use <repo> [--preset --tp --pp --max-num-seqs --kv-cache-dtype --max-model-len --no-tool-calls]"
        Write-Host "  stop"
        Write-Host "  chat [<prompt>] [--system X --max-tokens N --temperature T --show-thinking]   (no prompt = REPL)"
        Write-Host "  env [--bash]"
        Write-Host "  update"
        Write-Host ""
        Write-Host "Config at: $ConfigPath"
    }
}
