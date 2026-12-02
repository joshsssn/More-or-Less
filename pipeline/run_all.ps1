# Runs the whole offline precompute, French then English, without needing a network connection.
# Safe to start at any time: embeddings are checkpointed, so every step resumes where it stopped.
#
#   powershell -ExecutionPolicy Bypass -File pipeline\run_all.ps1
#
# Progress: Get-Content pipeline\cache\precompute_all.log -Wait

$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$log = Join-Path $PSScriptRoot "cache\precompute_all.log"
$env:HF_HUB_OFFLINE = "1"
$env:USE_HUB_KERNELS = "NO"
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONIOENCODING = "utf-8"
Set-Location $root

function Say($msg) { "$(Get-Date -Format 'HH:mm:ss') $msg" | Out-File -FilePath $log -Append -Encoding utf8 }

# Only one embedding job fits in 4 GB of VRAM: wait for any job already running.
while (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like '*02_embed*' -or $_.CommandLine -like '*03_postprocess*' }) {
    Say "waiting for the pipeline job already running..."
    Start-Sleep -Seconds 20
}

foreach ($lang in @("fr", "en")) {
    if (-not (Test-Path (Join-Path $PSScriptRoot "cache\vocab_$lang.json"))) { Say "[$lang] no vocabulary, skipped"; continue }
    foreach ($step in @("02_embed.py", "03_postprocess.py")) {
        Say "[$lang] starting $step"
        & $py (Join-Path $PSScriptRoot $step) --lang $lang 2>&1 |
            Where-Object { $_ -notmatch 'Warning|warn\(|Loading weights|^\s*$' } |
            ForEach-Object { "$_" | Out-File -FilePath $log -Append -Encoding utf8 }
        if ($LASTEXITCODE -ne 0) { Say "[$lang] $step FAILED (exit $LASTEXITCODE)"; break }
        Say "[$lang] finished $step"
    }
}
Say "ALL DONE"
