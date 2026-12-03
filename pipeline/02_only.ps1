# Re-embeds both languages (step 2 only). Progress: Get-Content pipeline\cache\precompute_all.log -Wait
$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$log = Join-Path $PSScriptRoot "cache\precompute_all.log"
$env:HF_HUB_OFFLINE = "1"; $env:USE_HUB_KERNELS = "NO"; $env:PYTHONUNBUFFERED = "1"; $env:PYTHONIOENCODING = "utf-8"
function Say($msg) { "$(Get-Date -Format 'HH:mm:ss') $msg" | Out-File -FilePath $log -Append -Encoding utf8 }
foreach ($lang in @("fr", "en")) {
    Say "[$lang] starting 02_embed.py"
    & $py (Join-Path $PSScriptRoot "02_embed.py") --lang $lang 2>&1 |
        Where-Object { $_ -notmatch 'Warning|warn\(|Loading weights|RemoteException|^\s*$' } |
        ForEach-Object { "$_" | Out-File -FilePath $log -Append -Encoding utf8 }
    Say "[$lang] finished 02_embed.py (exit $LASTEXITCODE)"
}
Say "EMBEDDINGS DONE"
