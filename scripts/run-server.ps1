#!/usr/bin/env pwsh
# Start llama-server with Hexagon NPU support
# Usage: .\run-server.ps1 [-Model <path>] [-Port 8080] [-Device HTP0]

param(
    [string]$Model,
    [string]$InstallDir = "C:\github\llama.cpp",
    [int]$Port = 8080,
    [string]$Device = "",  # empty = auto (GPU+NPU hybrid), "HTP0" = NPU forced
    [int]$Context = 2048
)

$env:ADSP_LIBRARY_PATH = "$InstallDir\pkg-snapdragon\lib"

if ($Device) {
    $env:D = $Device
    Write-Host "Device: $Device (NPU forced)" -ForegroundColor Cyan
} else {
    Write-Host "Device: auto (GPU + NPU hybrid)" -ForegroundColor Cyan
}

# Find a model if not specified
if (-not $Model) {
    $Model = Get-ChildItem "$InstallDir\models\*.gguf" | Select-Object -First 1
    if (-not $Model) {
        Write-Host "No model found. Download one first:" -ForegroundColor Red
        Write-Host '  huggingface-cli download unsloth/Qwen3.5-0.8B-GGUF Qwen3.5-0.8B-Q4_0.gguf --local-dir models'
        exit 1
    }
    Write-Host "Model: $($Model.Name)" -ForegroundColor Cyan
    $Model = $Model.FullName
} else {
    Write-Host "Model: $Model" -ForegroundColor Cyan
}

Write-Host "API: http://127.0.0.1:$Port/v1/chat/completions" -ForegroundColor Green
Write-Host ""

& "$InstallDir\pkg-snapdragon\bin\llama-server.exe" `
    --no-mmap `
    -m $Model `
    -ngl 99 `
    -c $Context `
    --host 127.0.0.1 `
    --port $Port
