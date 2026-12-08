param(
    [string]$InstallDir = (Join-Path $env:USERPROFILE "audio-cpp-streamtutor")
)
$ErrorActionPreference = "Stop"
$server = Join-Path $InstallDir "bin-cuda12.4-v0.9.7\audiocpp_server.exe"
$config = Join-Path $InstallDir "server-cuda-qwen3.json"
foreach ($path in @($server, $config)) {
    if (-not (Test-Path -LiteralPath $path)) {
        throw "Missing $path. Run scripts\setup_audio_cpp_cuda_qwen.py first."
    }
}
$settings = Get-Content -LiteralPath $config -Raw | ConvertFrom-Json
if ($settings.host -ne "127.0.0.1" -or $settings.backend -ne "cuda") {
    throw "The Qwen test configuration must use localhost and the CUDA backend."
}
$port = [int]$settings.port
if (Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue) {
    throw "Port $port is already listening. Nothing was stopped; inspect the process before retrying."
}
Write-Host "Starting the separate Qwen CUDA test server on port $port. Keep this window open."
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    & nvidia-smi --query-gpu=memory.free,memory.total --format=csv,noheader
}
& $server --config $config --no-ui
if ($LASTEXITCODE -ne 0) { throw "Qwen CUDA test server exited with code $LASTEXITCODE" }
