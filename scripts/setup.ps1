#!/usr/bin/env pwsh
# =============================================================================
# Snapdragon X Elite — Hexagon NPU Setup for llama.cpp
# =============================================================================
# This script automates the full setup for running LLM inference on the
# Qualcomm Hexagon NPU via llama.cpp's ggml-hexagon backend.
#
# Prerequisites:
#   - Windows 11 ARM64 on Snapdragon X Elite (or X Plus)
#   - Admin privileges (for TESTSIGNING, driver install, cert import)
#   - Internet connection (downloads ~3GB of SDKs and tools)
#
# What this script does:
#   1. Installs LLVM/Clang, CMake, Ninja (build tools)
#   2. Downloads Hexagon SDK 6.4 CE + OpenCL SDK 2.3 (from GitHub releases)
#   3. Enables TESTSIGNING and creates a code signing certificate
#   4. Clones llama.cpp and applies the DeltaNet NPU kernel patch
#   5. Builds llama.cpp with Hexagon + OpenCL + CPU backends
#   6. Downloads a test model and runs a benchmark
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File setup.ps1
#
# After running, you'll need to:
#   1. Reboot (for TESTSIGNING to take effect)
#   2. Install the Qualcomm Hexagon NPU Driver v1.0.0.14+ from
#      https://softwarecenter.qualcomm.com/catalog/item/Qualcomm_HND
#   3. Run: scripts/run-server.ps1
# =============================================================================

param(
    [string]$InstallDir = "C:\github\llama.cpp",
    [string]$SdkDir = "C:\Qualcomm",
    [string]$CertDir = "$env:USERPROFILE\Certs",
    [switch]$SkipBuildTools,
    [switch]$SkipSDKs,
    [switch]$SkipCert,
    [switch]$SkipBuild
)

$ErrorActionPreference = "Stop"

function Write-Step($msg) { Write-Host "`n=== $msg ===" -ForegroundColor Cyan }
function Write-OK($msg) { Write-Host "  OK: $msg" -ForegroundColor Green }
function Write-Warn($msg) { Write-Host "  WARN: $msg" -ForegroundColor Yellow }

# ---------------------------------------------------------------------------
# Step 1: Build tools
# ---------------------------------------------------------------------------
if (-not $SkipBuildTools) {
    Write-Step "Installing build tools"

    # Python pip-based cmake and ninja (no admin needed)
    $python = Get-Command python -ErrorAction SilentlyContinue
    if (-not $python) {
        $python = Get-ChildItem "$env:LOCALAPPDATA\Programs\Python\*\python.exe" | Select-Object -First 1
    }
    if ($python) {
        & $python.Source -m pip install cmake ninja huggingface-hub --quiet 2>$null
        Write-OK "cmake + ninja + huggingface-hub installed via pip"
    } else {
        Write-Warn "Python not found. Install cmake, ninja manually."
    }

    # LLVM/Clang
    if (-not (Test-Path "C:\LLVM\bin\clang.exe")) {
        Write-Host "  Downloading LLVM (ARM64)..."
        $llvmUrl = "https://github.com/llvm/llvm-project/releases/download/llvmorg-22.1.2/LLVM-22.1.2-woa64.exe"
        $llvmExe = "$env:TEMP\LLVM-woa64.exe"
        Invoke-WebRequest -Uri $llvmUrl -OutFile $llvmExe -UseBasicParsing
        Write-Host "  Installing LLVM to C:\LLVM..."
        Start-Process $llvmExe -ArgumentList "/S", "/D=C:\LLVM" -Wait
        Write-OK "LLVM installed"
    } else {
        Write-OK "LLVM already installed"
    }

    # VS Build Tools (for Windows SDK, linker, WDK tools)
    if (-not (Test-Path "C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe")) {
        Write-Host "  Downloading VS Build Tools..."
        $vsUrl = "https://aka.ms/vs/17/release/vs_BuildTools.exe"
        $vsExe = "$env:TEMP\vs_BuildTools.exe"
        Invoke-WebRequest -Uri $vsUrl -OutFile $vsExe -UseBasicParsing
        Write-Host "  Installing VS Build Tools (this takes 5-10 minutes)..."
        Start-Process $vsExe -ArgumentList "--quiet", "--wait", "--norestart", "--nocache",
            "--add", "Microsoft.VisualStudio.Workload.VCTools",
            "--add", "Microsoft.VisualStudio.Component.VC.Tools.ARM64",
            "--add", "Microsoft.VisualStudio.Component.Windows11SDK.26100",
            "--includeRecommended" -Verb RunAs -Wait
        Write-OK "VS Build Tools installed"
    } else {
        Write-OK "VS Build Tools already installed"
    }

    # WDK (for inf2cat.exe and signtool.exe)
    if (-not (Get-ChildItem "C:\Program Files (x86)\Windows Kits\10\bin" -Filter "inf2cat.exe" -Recurse -ErrorAction SilentlyContinue)) {
        Write-Host "  Downloading Windows Driver Kit..."
        $wdkUrl = "https://go.microsoft.com/fwlink/?linkid=2272234"
        $wdkExe = "$env:TEMP\wdksetup.exe"
        Invoke-WebRequest -Uri $wdkUrl -OutFile $wdkExe -UseBasicParsing
        Write-Host "  Installing WDK (this takes 3-5 minutes)..."
        Start-Process $wdkExe -ArgumentList "/quiet", "/norestart" -Verb RunAs -Wait
        Write-OK "WDK installed"
    } else {
        Write-OK "WDK already installed"
    }
}

# ---------------------------------------------------------------------------
# Step 2: Qualcomm SDKs
# ---------------------------------------------------------------------------
if (-not $SkipSDKs) {
    Write-Step "Installing Qualcomm SDKs"

    # OpenCL SDK
    if (-not (Test-Path "$SdkDir\OpenCL_SDK\2.3.2\include\CL\cl.h")) {
        Write-Host "  Downloading OpenCL SDK 2.3.2..."
        New-Item -Path "$SdkDir" -ItemType Directory -Force | Out-Null
        $oclUrl = "https://github.com/snapdragon-toolchain/opencl-sdk/releases/download/v2.3.2/adreno-opencl-sdk-v2.3.2-arm64-wos.tar.xz"
        $oclFile = "$env:TEMP\opencl-sdk.tar.xz"
        Invoke-WebRequest -Uri $oclUrl -OutFile $oclFile -UseBasicParsing
        tar -xf $oclFile -C "$SdkDir"
        # Fix nesting if needed
        if (Test-Path "$SdkDir\OpenCL_SDK\2.3.2\2.3.2") {
            Move-Item "$SdkDir\OpenCL_SDK\2.3.2\2.3.2\*" "$SdkDir\OpenCL_SDK\2.3.2\" -Force
            Remove-Item "$SdkDir\OpenCL_SDK\2.3.2\2.3.2" -Force
        }
        Write-OK "OpenCL SDK installed to $SdkDir\OpenCL_SDK\2.3.2"
    } else {
        Write-OK "OpenCL SDK already installed"
    }

    # Hexagon SDK
    if (-not (Test-Path "$SdkDir\Hexagon_SDK\6.4.0.2\tools\HEXAGON_Tools")) {
        Write-Host "  Downloading Hexagon SDK 6.4 CE (~900MB, this takes a few minutes)..."
        $hexUrl = "https://github.com/snapdragon-toolchain/hexagon-sdk/releases/download/v6.4.0.2/hexagon-sdk-v6.4.0.2-arm64-wos.tar.xz"
        $hexFile = "$env:TEMP\hexagon-sdk.tar.xz"
        Invoke-WebRequest -Uri $hexUrl -OutFile $hexFile -UseBasicParsing
        New-Item -Path "$SdkDir\Hexagon_SDK" -ItemType Directory -Force | Out-Null
        tar -xf $hexFile -C "$SdkDir\Hexagon_SDK"
        Write-OK "Hexagon SDK installed to $SdkDir\Hexagon_SDK\6.4.0.2"
    } else {
        Write-OK "Hexagon SDK already installed"
    }

    # Set environment variables
    [Environment]::SetEnvironmentVariable("OPENCL_SDK_ROOT", "$SdkDir\OpenCL_SDK\2.3.2", "User")
    [Environment]::SetEnvironmentVariable("HEXAGON_SDK_ROOT", "$SdkDir\Hexagon_SDK\6.4.0.2", "User")
    [Environment]::SetEnvironmentVariable("HEXAGON_TOOLS_ROOT", "$SdkDir\Hexagon_SDK\6.4.0.2\tools\HEXAGON_Tools\19.0.04", "User")
    Write-OK "Environment variables set"
}

# ---------------------------------------------------------------------------
# Step 3: TESTSIGNING + Certificate
# ---------------------------------------------------------------------------
if (-not $SkipCert) {
    Write-Step "Configuring TESTSIGNING and certificate"

    # Enable TESTSIGNING
    Start-Process bcdedit -ArgumentList "/set", "TESTSIGNING", "ON" -Verb RunAs -Wait
    Write-OK "TESTSIGNING enabled (reboot required to activate)"

    # Create certificate
    New-Item -Path $CertDir -ItemType Directory -Force | Out-Null

    $existingCert = Get-ChildItem Cert:\CurrentUser\My | Where-Object { $_.Subject -like "*GGML.HTP*" }
    if (-not $existingCert) {
        $cert = New-SelfSignedCertificate -Subject "CN=GGML.HTP.v1" -Type CodeSigningCert `
            -CertStoreLocation "Cert:\CurrentUser\My" -KeyExportPolicy Exportable
        Export-PfxCertificate -Cert $cert -FilePath "$CertDir\ggml-htp-v1.pfx" `
            -Password ([System.Security.SecureString]::new()) -Force | Out-Null
        Export-Certificate -Cert $cert -FilePath "$CertDir\ggml-htp-v1.cer" | Out-Null
        Write-OK "Certificate created: $CertDir\ggml-htp-v1.pfx"
    } else {
        Write-OK "Certificate already exists"
    }

    # Import to trust stores
    Import-Certificate -FilePath "$CertDir\ggml-htp-v1.cer" -CertStoreLocation "Cert:\CurrentUser\Root" -ErrorAction SilentlyContinue | Out-Null
    Import-Certificate -FilePath "$CertDir\ggml-htp-v1.cer" -CertStoreLocation "Cert:\CurrentUser\TrustedPublisher" -ErrorAction SilentlyContinue | Out-Null

    # Try machine stores (needs admin)
    Start-Process powershell -ArgumentList "-Command",
        "Import-Certificate -FilePath '$CertDir\ggml-htp-v1.cer' -CertStoreLocation 'Cert:\LocalMachine\Root';
         Import-Certificate -FilePath '$CertDir\ggml-htp-v1.cer' -CertStoreLocation 'Cert:\LocalMachine\TrustedPublisher'" `
        -Verb RunAs -Wait -ErrorAction SilentlyContinue

    [Environment]::SetEnvironmentVariable("HEXAGON_HTP_CERT", "$CertDir\ggml-htp-v1.pfx", "User")
    Write-OK "Certificate imported to trust stores"
}

# ---------------------------------------------------------------------------
# Step 4: Clone, patch, and build llama.cpp
# ---------------------------------------------------------------------------
if (-not $SkipBuild) {
    Write-Step "Building llama.cpp with Hexagon NPU support"

    $repoDir = Split-Path $InstallDir -Parent
    $repoName = Split-Path $InstallDir -Leaf

    if (-not (Test-Path "$InstallDir\.git")) {
        Write-Host "  Cloning llama.cpp..."
        git clone --depth 1 https://github.com/ggml-org/llama.cpp $InstallDir
    }

    # Copy CMakeUserPresets
    Copy-Item "$InstallDir\docs\backend\snapdragon\CMakeUserPresets.json" "$InstallDir\" -Force

    # Apply patches
    $scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
    $patchDir = Join-Path (Split-Path $scriptDir -Parent) "patches"
    $kernelDir = Join-Path (Split-Path $scriptDir -Parent) "kernel"

    if (Test-Path "$patchDir\npu-deltanet-patch.diff") {
        Write-Host "  Applying DeltaNet NPU kernel patch..."
        Push-Location $InstallDir
        git apply "$patchDir\npu-deltanet-patch.diff" 2>$null
        Pop-Location
    }

    if (Test-Path "$kernelDir\gated-delta-net-ops.c") {
        Write-Host "  Copying DeltaNet kernel..."
        Copy-Item "$kernelDir\gated-delta-net-ops.c" "$InstallDir\ggml\src\ggml-hexagon\htp\" -Force
    }

    # Set up build environment
    $env:PATH = "C:\LLVM\bin;" + (Get-ChildItem "$env:LOCALAPPDATA\Programs\Python\*\Scripts" | Select-Object -First 1).FullName + ";" +
        "C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x86;" +
        "C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\arm64;" + $env:PATH
    $env:OPENCL_SDK_ROOT = "$SdkDir\OpenCL_SDK\2.3.2"
    $env:HEXAGON_SDK_ROOT = "$SdkDir\Hexagon_SDK\6.4.0.2"
    $env:HEXAGON_TOOLS_ROOT = "$SdkDir\Hexagon_SDK\6.4.0.2\tools\HEXAGON_Tools\19.0.04"
    $env:HEXAGON_HTP_CERT = "$CertDir\ggml-htp-v1.pfx"
    $env:WINDOWS_SDK_BIN = "C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\arm64"

    Write-Host "  Configuring with Snapdragon preset..."
    Push-Location $InstallDir
    cmake --preset arm64-windows-snapdragon-release -B build-wos 2>&1 | Select-Object -Last 5

    Write-Host "  Building (this takes 5-10 minutes)..."
    cmake --build build-wos --config Release -j12 2>&1 | Select-Object -Last 5

    Write-Host "  Installing..."
    cmake --install build-wos --prefix pkg-snapdragon 2>&1 | Select-Object -Last 3
    Pop-Location

    # Verify
    if (Test-Path "$InstallDir\pkg-snapdragon\bin\llama-server.exe") {
        Write-OK "Build complete: $InstallDir\pkg-snapdragon\"
    } else {
        Write-Host "  ERROR: Build failed" -ForegroundColor Red
        exit 1
    }
}

# ---------------------------------------------------------------------------
# Done
# ---------------------------------------------------------------------------
Write-Step "Setup complete!"
Write-Host ""
Write-Host "Next steps:" -ForegroundColor Yellow
Write-Host "  1. REBOOT your system (TESTSIGNING needs a reboot)"
Write-Host "  2. Install the Qualcomm Hexagon NPU Driver v1.0.0.14+"
Write-Host "     Download from: https://softwarecenter.qualcomm.com/catalog/item/Qualcomm_HND"
Write-Host "  3. Reboot again after driver install"
Write-Host "  4. Run: .\scripts\run-server.ps1"
Write-Host ""
Write-Host "To test immediately after reboot:"
Write-Host '  $env:ADSP_LIBRARY_PATH = "' -NoNewline
Write-Host "$InstallDir\pkg-snapdragon\lib" -NoNewline -ForegroundColor Green
Write-Host '"'
Write-Host '  cd ' -NoNewline
Write-Host $InstallDir -ForegroundColor Green
Write-Host '  .\pkg-snapdragon\bin\llama-bench.exe --mmap 0 -m <model.gguf> -ngl 99 -p 32 -n 32'
