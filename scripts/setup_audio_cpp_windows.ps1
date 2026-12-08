param(
    [string]$InstallDir = (Join-Path $env:USERPROFILE "audio-cpp-streamtutor")
)
$ErrorActionPreference = "Stop"

# Pinned CPU release and Kokoro model. Nothing is written into the Git repo.
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python)) {
    throw "StreamTutor Python was not found at $python. Create the project's .venv first."
}
New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
$binDir = Join-Path $InstallDir "bin"
$modelDir = Join-Path $InstallDir "models"
New-Item -ItemType Directory -Force -Path $binDir, $modelDir | Out-Null

function Download-Verified([string]$Url, [string]$Destination, [string]$Sha256) {
    if (Test-Path -LiteralPath $Destination) {
        $actual = (Get-FileHash -LiteralPath $Destination -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($actual -ne $Sha256) {
            throw "Existing file has a different SHA-256: $Destination. Move it aside before retrying."
        }
        Write-Host "Verified existing file: $Destination"
        return
    }
    $partial = "$Destination.download"
    Write-Host "Downloading $Destination ..."
    try {
        Invoke-WebRequest -Uri $Url -OutFile $partial -UseBasicParsing
        $actual = (Get-FileHash -LiteralPath $partial -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($actual -ne $Sha256) { throw "Download SHA-256 did not match for $Destination" }
        Move-Item -LiteralPath $partial -Destination $Destination
    } finally {
        if (Test-Path -LiteralPath $partial) { Remove-Item -LiteralPath $partial -Force }
    }
}

$archive = Join-Path $InstallDir "audio-v0.9.7-bin-windows-x64-cpu-portable.zip"
Download-Verified "https://github.com/0xShug0/audio.cpp/releases/download/v0.9.7/audio-v0.9.7-bin-windows-x64-cpu-portable.zip" $archive "d6eb194ad9e009d962ac0274825bb042e12d9db82976ca992d6c27cbc6bd078f"
$server = Join-Path $binDir "audiocpp_server.exe"
if (-not (Test-Path -LiteralPath $server)) {
    Expand-Archive -LiteralPath $archive -DestinationPath $binDir -Force
}
if (-not (Test-Path -LiteralPath $server)) { throw "Server executable missing in $binDir" }

$model = Join-Path $modelDir "kokoro-82m-q8_0.gguf"
Download-Verified "https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/406756ee8e3b16e902ce40112986c1010775f888/Kokoro-82M-GGUF/kokoro-82m-q8_0.gguf" $model "5d800fd204029302c10313daeafdb31c875c7c29ae31974d0d156cc7f512d1d0"

# Isolate eSpeak from the thesis environment. The external server uses the DLL
# and data files; Python is only needed to install and locate that package.
$espeakEnv = Join-Path $InstallDir "espeak-env"
$espeakPython = Join-Path $espeakEnv "Scripts\python.exe"
if (-not (Test-Path -LiteralPath $espeakPython)) {
    & $python -m venv $espeakEnv
    if ($LASTEXITCODE -ne 0) { throw "Could not create the isolated eSpeak environment." }
}
# A missing package is expected on first setup. Report it on stdout and exit
# successfully: Windows PowerShell 5 treats redirected native stderr as a
# terminating NativeCommandError when ErrorActionPreference is Stop.
$espeakState = & $espeakPython -c "import importlib.util; print('installed' if importlib.util.find_spec('espeakng_loader') else 'missing')"
if ($LASTEXITCODE -ne 0) { throw "Could not inspect the isolated eSpeak environment." }
if ($espeakState -eq "missing") {
    & $espeakPython -m pip install "espeakng-loader==0.2.4"
    if ($LASTEXITCODE -ne 0) { throw "Could not install eSpeak runtime files." }
} elseif ($espeakState -ne "installed") {
    throw "Unexpected response while checking the isolated eSpeak environment: $espeakState"
}

$configPath = Join-Path $InstallDir "server.json"
if (-not (Test-Path -LiteralPath $configPath)) {
    $config = @{
        host = "127.0.0.1"; port = 8097; backend = "cpu"; threads = 4
        lazy_load = $true; max_loaded_models = 1
        models = @(@{
            id = "streamtutor-tts"; family = "kokoro_tts"; path = $model
            task = "tts"; mode = "streaming"; default_voice_preset = @{voice_id = "af_heart"}
        })
    }
    # Windows PowerShell 5's Set-Content -Encoding UTF8 writes a BOM.
    $json = $config | ConvertTo-Json -Depth 10
    [System.IO.File]::WriteAllText($configPath, $json, [System.Text.UTF8Encoding]::new($false))
} else {
    Write-Host "Keeping the existing server configuration: $configPath"
}

Write-Host "Setup complete. Start the server with:"
Write-Host "  powershell -NoProfile -ExecutionPolicy Bypass -File scripts\start_audio_cpp_windows.ps1"
Write-Host "Installation: $InstallDir"
