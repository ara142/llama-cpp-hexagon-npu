#!/usr/bin/env pwsh
# Run benchmarks comparing CPU vs GPU vs NPU
# Usage: .\benchmark.ps1 [-Model <path>]

param(
    [string]$Model,
    [string]$InstallDir = "C:\github\llama.cpp"
)

$env:ADSP_LIBRARY_PATH = "$InstallDir\pkg-snapdragon\lib"

if (-not $Model) {
    $Model = (Get-ChildItem "$InstallDir\models\*.gguf" | Select-Object -First 1).FullName
    if (-not $Model) {
        Write-Host "No model found in $InstallDir\models\" -ForegroundColor Red
        exit 1
    }
}

$bench = "$InstallDir\pkg-snapdragon\bin\llama-bench.exe"
$modelName = Split-Path $Model -Leaf

Write-Host "Benchmarking: $modelName" -ForegroundColor Cyan
Write-Host "=" * 70

Write-Host "`n--- CPU only (ngl=0) ---" -ForegroundColor Yellow
& $bench --mmap 0 -m $Model -ngl 0 -p 32 -n 32 -r 2

Write-Host "`n--- GPU + NPU hybrid (ngl=99, auto) ---" -ForegroundColor Yellow
& $bench --mmap 0 -m $Model -ngl 99 -p 32 -n 32 -r 2

Write-Host "`n--- NPU forced (HTP0) ---" -ForegroundColor Yellow
$env:D = "HTP0"
& $bench --mmap 0 -m $Model -ngl 99 --device HTP0 -p 32 -n 32 -r 2
Remove-Item Env:D -ErrorAction SilentlyContinue

Write-Host "`n--- GPU forced (OpenCL) ---" -ForegroundColor Yellow
& $bench --mmap 0 -m $Model -ngl 99 --device GPUOpenCL -p 32 -n 32 -r 2
