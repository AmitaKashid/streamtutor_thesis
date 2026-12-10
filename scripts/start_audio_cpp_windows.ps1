param(
    [string]$InstallDir = (Join-Path $env:USERPROFILE "audio-cpp-streamtutor"),
    [string]$ConfigPath = ""
)
$ErrorActionPreference = "Stop"
$server = Join-Path $InstallDir "bin\audiocpp_server.exe"
$config = if ($ConfigPath) { $ConfigPath } else { Join-Path $InstallDir "server.json" }
$python = Join-Path $InstallDir "espeak-env\Scripts\python.exe"
foreach ($path in @($server, $config, $python)) {
    if (-not (Test-Path -LiteralPath $path)) {
        throw "Missing $path. Run scripts\setup_audio_cpp_windows.ps1 first."
    }
}
$library = & $python -c "import espeakng_loader; print(espeakng_loader.get_library_path())"
if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $library)) { throw "eSpeak DLL is unavailable." }
$libraryDir = Split-Path -Parent $library
$env:PATH = "$libraryDir;$env:PATH"
$env:ESPEAK_DATA_PATH = $libraryDir
Write-Host "Starting audio.cpp. Keep this window open while using the tutor."
Write-Host "Server configuration: $config"
& $server --config $config --no-ui
if ($LASTEXITCODE -ne 0) { throw "audio.cpp exited with code $LASTEXITCODE" }
