param(
    [string]$InstallDir = (Join-Path $env:USERPROFILE "audio-cpp-streamtutor")
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root ".venv\Scripts\python.exe"
$serverConfig = Join-Path $InstallDir "server.json"
$models = Join-Path $InstallDir "models\Voxtral-4B-TTS-2603-GGUF"
$weights = Join-Path $models "voxtral-4b-tts-2603-q8_0.gguf"
$partial = "$weights.download"
$sha = "46eca2bfc66c89c415b66995d3544e91dea3320c93765ec0596f5c616354972d"
$url = "https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/f861648c0c1f4da9f18e9a0ce5e217b0679bb2f5/Voxtral-4B-TTS-2603-GGUF/voxtral-4b-tts-2603-q8_0.gguf"
foreach ($required in @($python, $serverConfig)) {
    if (-not (Test-Path -LiteralPath $required)) { throw "Missing $required. Run the existing audio.cpp setup first." }
}
New-Item -ItemType Directory -Force -Path $models | Out-Null
if (-not (Test-Path -LiteralPath $weights)) {
    Write-Host "Downloading Voxtral Q8 (about 4.72 GB); interrupted downloads can be resumed."
    & curl.exe --fail --location --retry 3 --continue-at - --output $partial $url
    if ($LASTEXITCODE -ne 0) { throw "Voxtral download failed. Re-run this command to resume it." }
    $actual = (Get-FileHash -LiteralPath $partial -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actual -ne $sha) { throw "Voxtral checksum mismatch. The partial file was kept at $partial; inspect or move it before retrying." }
    Move-Item -LiteralPath $partial -Destination $weights
} else {
    $actual = (Get-FileHash -LiteralPath $weights -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actual -ne $sha) { throw "Existing Voxtral file has a different checksum: $weights. It was not changed." }
    Write-Host "Verified the existing Voxtral model."
}
& $python (Join-Path $PSScriptRoot "register_audio_cpp_model.py") voxtral --model-path $weights --server-config $serverConfig
if ($LASTEXITCODE -ne 0) { throw "Voxtral was downloaded but could not be registered; see the error above." }
Write-Host "Restart the audio.cpp server, then run:"
Write-Host '  .venv\Scripts\python.exe scripts\probe_audio_cpp.py --model voxtral --output "%TEMP%\voxtral-test.wav"'
Write-Host "The model has a CC BY-NC 4.0 license and uses preset voices."
