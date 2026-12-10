param(
    [string]$InstallDir = (Join-Path $env:USERPROFILE "audio-cpp-streamtutor"),
    [string]$ConfigPath = ""
)
$ErrorActionPreference = "Stop"
$server = Join-Path $InstallDir "bin-cuda12.4-v0.9.7\audiocpp_server.exe"
$config = if ($ConfigPath) { $ConfigPath } else { Join-Path $InstallDir "server-cuda-multi.json" }
$python = Join-Path $InstallDir "espeak-env\Scripts\python.exe"
foreach ($path in @($server, $config, $python)) {
    if (-not (Test-Path -LiteralPath $path)) {
        throw "Missing $path. Prepare the multi-model config and existing eSpeak runtime first."
    }
}
$settings = Get-Content -LiteralPath $config -Raw | ConvertFrom-Json
if ($settings.host -ne "127.0.0.1" -or $settings.backend -ne "cuda" -or
    [int]$settings.port -ne 8098 -or [int]$settings.max_loaded_models -ne 1 -or
    -not $settings.lazy_load) {
    throw "The multi-model server must use localhost:8098, CUDA, lazy loading, and one resident model."
}
if (Get-NetTCPConnection -LocalPort 8098 -State Listen -ErrorAction SilentlyContinue) {
    throw "Port 8098 is already listening. Stop the Qwen-only CUDA server in its own window first."
}
$library = & $python -c "import espeakng_loader; print(espeakng_loader.get_library_path())"
if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $library)) { throw "eSpeak DLL is unavailable." }
$libraryDir = Split-Path -Parent $library
$env:PATH = "$libraryDir;$env:PATH"
$env:ESPEAK_DATA_PATH = $libraryDir
Write-Host "Starting the multi-model CUDA server on port 8098. Keep this window open."
Write-Host "Models load on first use; switching models can require a reload and sufficient GPU memory."
& $server --config $config --no-ui
if ($LASTEXITCODE -ne 0) { throw "audio.cpp exited with code $LASTEXITCODE" }
