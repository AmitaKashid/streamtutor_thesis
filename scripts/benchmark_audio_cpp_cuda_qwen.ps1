param(
    [string]$InstallDir = (Join-Path $env:USERPROFILE "audio-cpp-streamtutor")
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root ".venv\Scripts\python.exe"
$server = Join-Path $InstallDir "bin-cuda12.4-v0.9.7\audiocpp_server.exe"
$config = Join-Path $InstallDir "server-cuda-qwen3.json"
foreach ($path in @($python, $server, $config)) {
    if (-not (Test-Path -LiteralPath $path)) { throw "Missing $path. Run the CUDA setup first." }
}
$settings = Get-Content -LiteralPath $config -Raw | ConvertFrom-Json
if ($settings.host -ne "127.0.0.1" -or $settings.backend -ne "cuda") {
    throw "The Qwen test configuration must use localhost and CUDA."
}
$port = [int]$settings.port
if (Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue) {
    throw "Test port $port is already listening. Nothing was stopped."
}

# Only stop the two specific, unused alternative STT services that the user
# approved stopping temporarily. Validate every target before stopping either.
$targets = @(
    @{ Name = "Mega-ASR"; Port = 8095; Pattern = "mega_asr_server:app"; Directory = (Join-Path $root "mega_asr_runtime") },
    @{ Name = "Parakeet"; Port = 8096; Pattern = "parakeet_service\.main:app"; Directory = (Join-Path $root "parakeet_runtime") }
)
foreach ($target in $targets) {
    $owners = @(Get-NetTCPConnection -LocalPort $target.Port -State Listen -ErrorAction SilentlyContinue |
        Select-Object -ExpandProperty OwningProcess -Unique)
    if ($owners.Count -gt 1) { throw "Multiple processes listen on port $($target.Port). Nothing was stopped." }
    if ($owners.Count -eq 1) {
        $process = Get-CimInstance Win32_Process -Filter "ProcessId=$($owners[0])"
        if ($null -eq $process -or $process.Name -notmatch '^python(?:w)?\.exe$' -or
            $process.CommandLine -notmatch $target.Pattern) {
            throw "Unrecognized listener on port $($target.Port). Nothing was stopped."
        }
        $target.Pid = [int]$owners[0]
        $target.Python = Join-Path $target.Directory ".venv\Scripts\python.exe"
        if (-not (Test-Path -LiteralPath $target.Python)) {
            throw "Cannot find $($target.Name)'s restart executable: $($target.Python). Nothing was stopped."
        }
    }
}

$stopped = @()
$testProcess = $null
$probeFailed = $false
$oldBase = $env:AUDIOCPP_QWEN3_BASE_URL
$oldIdle = $env:AUDIOCPP_IDLE_TIMEOUT_S
$logPrefix = Join-Path $env:TEMP ("streamtutor-qwen-cuda-" + [guid]::NewGuid().ToString("N"))
try {
    foreach ($target in $targets) {
        if ($target.ContainsKey("Pid")) {
            Write-Host "Temporarily stopping $($target.Name) on port $($target.Port) (PID $($target.Pid))."
            Stop-Process -Id $target.Pid -ErrorAction Stop
            $stopped += $target
            try { Wait-Process -Id $target.Pid -Timeout 15 -ErrorAction SilentlyContinue } catch { }
        }
    }
    Write-Host "GPU memory after stopping the approved services:"
    if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
        & nvidia-smi --query-gpu=memory.free,memory.total --format=csv,noheader
    }
    $serverArgs = @("--config", ('"{0}"' -f $config), "--no-ui")
    $testProcess = Start-Process -FilePath $server -ArgumentList $serverArgs -PassThru `
        -RedirectStandardOutput "$logPrefix.out.log" -RedirectStandardError "$logPrefix.err.log"
    $url = "http://127.0.0.1:$port"
    $ready = $false
    for ($attempt = 0; $attempt -lt 45; $attempt++) {
        if ($testProcess.HasExited) { break }
        try {
            $health = Invoke-RestMethod -Uri "$url/health" -TimeoutSec 2
            if ($health.status -eq "ok" -and $health.backend -eq "cuda") { $ready = $true; break }
        } catch { }
        Start-Sleep -Seconds 1
        $testProcess.Refresh()
    }
    if (-not $ready) { throw "CUDA server did not become ready. See $logPrefix.err.log and $logPrefix.out.log." }
    Write-Host "CUDA server is ready. The format check and synthesis may take a few minutes."
    $env:AUDIOCPP_QWEN3_BASE_URL = $url
    $env:AUDIOCPP_IDLE_TIMEOUT_S = "900"
    Push-Location $root
    try {
        & $python scripts\probe_audio_cpp.py --model qwen3 --output "$logPrefix.wav"
        if ($LASTEXITCODE -ne 0) { $probeFailed = $true }
    } finally { Pop-Location }
} finally {
    $env:AUDIOCPP_QWEN3_BASE_URL = $oldBase
    $env:AUDIOCPP_IDLE_TIMEOUT_S = $oldIdle
    if ($null -ne $testProcess) {
        $testProcess.Refresh()
        if (-not $testProcess.HasExited) {
            Stop-Process -Id $testProcess.Id -ErrorAction SilentlyContinue
            try { Wait-Process -Id $testProcess.Id -Timeout 15 -ErrorAction SilentlyContinue } catch { }
        }
    }
    foreach ($target in $stopped) {
        try {
            if (Get-NetTCPConnection -LocalPort $target.Port -State Listen -ErrorAction SilentlyContinue) {
                Write-Warning "Port $($target.Port) is already listening; not starting a duplicate $($target.Name)."
                continue
            }
            Write-Host "Restarting $($target.Name) in a separate window. It may take time to load."
            $module = if ($target.Name -eq "Mega-ASR") { "mega_asr_server:app" } else { "parakeet_service.main:app" }
            $oldDevice = $env:DEVICE; $oldPrecision = $env:MODEL_PRECISION; $oldRate = $env:TARGET_SR
            try {
                if ($target.Name -eq "Parakeet") {
                    $env:DEVICE = "cuda"; $env:MODEL_PRECISION = "fp16"; $env:TARGET_SR = "16000"
                }
                Start-Process -FilePath $target.Python -WorkingDirectory $target.Directory `
                    -ArgumentList @("-m", "uvicorn", $module, "--host", "127.0.0.1", "--port", [string]$target.Port) | Out-Null
            } finally {
                $env:DEVICE = $oldDevice; $env:MODEL_PRECISION = $oldPrecision; $env:TARGET_SR = $oldRate
            }
        } catch { Write-Warning "Could not restart $($target.Name): $_" }
    }
    Write-Host "CUDA test logs: $logPrefix.out.log and $logPrefix.err.log"
    if ($stopped.Count -gt 0) { Write-Host "Check the restarted STT windows for readiness or errors." }
}
if ($probeFailed) { throw "Qwen CUDA synthesis failed; see the probe and CUDA server logs above." }
