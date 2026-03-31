# llama.cpp Hexagon NPU on Snapdragon X Elite (Windows)

Run LLM inference on the Qualcomm Hexagon NPU using llama.cpp's `ggml-hexagon` backend on Windows ARM64 Snapdragon X Elite laptops.

**Includes the first-ever Hexagon NPU kernel for Qwen3.5's DeltaNet (Gated Delta Net) attention mechanism.** This op is not supported by any other accelerator framework (not ONNX, not QNN, not CoreML, not TensorRT) — only CUDA and this kernel.

## What This Is

This repository contains:

1. **A DeltaNet kernel for the Hexagon DSP** (`kernel/gated-delta-net-ops.c`) — implements `GGML_OP_GATED_LINEAR_ATTN` with HVX vector intrinsics for the Hexagon Tensor Processor
2. **A patch for llama.cpp** (`patches/npu-deltanet-patch.diff`) — registers the kernel in the ggml-hexagon backend + fixes the Inf2Cat OS version for Windows builds
3. **Automated setup scripts** for Windows ARM64 — handles SDK installation, TESTSIGNING, certificate creation, building, and signing
4. **Benchmark scripts** for comparing CPU vs GPU vs NPU performance

## Hardware Requirements

- **Snapdragon X Elite** (X1E80100) or **Snapdragon X Plus** laptop
- **Windows 11 ARM64** (build 26100+)
- ~25GB free disk space (SDKs + build tools + models)
- Willingness to **disable Secure Boot** (required for unsigned HTP driver loading)

## Quick Start

```powershell
# Clone this repo
git clone https://github.com/YOUR_USERNAME/llama-cpp-hexagon-npu
cd llama-cpp-hexagon-npu

# Run the setup script (installs everything, takes ~20 minutes)
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1

# Reboot (required for TESTSIGNING)
Restart-Computer
```

After reboot:

1. **Install the Qualcomm Hexagon NPU Driver** (v1.0.0.14+) from [Qualcomm Software Center](https://softwarecenter.qualcomm.com/catalog/item/Qualcomm_HND) — free Qualcomm account required
2. **Reboot again** (driver needs reboot to activate)
3. **Download a model and run:**

```powershell
cd C:\github\llama.cpp

# Download a model (pick one):
# Standard transformer (best NPU support):
huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct-GGUF qwen2.5-1.5b-instruct-q4_0.gguf --local-dir models

# DeltaNet architecture (uses our custom kernel):
huggingface-cli download unsloth/Qwen3.5-0.8B-GGUF Qwen3.5-0.8B-Q4_0.gguf --local-dir models

# Start the server
.\scripts\run-server.ps1
```

The server exposes an OpenAI-compatible API at `http://127.0.0.1:8080/v1/chat/completions`.

## Manual Setup (Step by Step)

If the automated script doesn't work, follow these steps:

### 1. Install Build Tools

```powershell
# LLVM/Clang (compiler for ARM64)
# Download from: https://github.com/llvm/llvm-project/releases (LLVM-*-woa64.exe)
# Install to C:\LLVM

# VS Build Tools (for Windows SDK headers and linker)
# Download from: https://aka.ms/vs/17/release/vs_BuildTools.exe
# Install with: --add Microsoft.VisualStudio.Workload.VCTools --add Microsoft.VisualStudio.Component.VC.Tools.ARM64

# Windows Driver Kit (for inf2cat.exe and signtool.exe)
# Download from: https://go.microsoft.com/fwlink/?linkid=2272234

# CMake + Ninja (build system)
pip install cmake ninja
```

### 2. Install Qualcomm SDKs

```powershell
# OpenCL SDK 2.3.2 (small, from GitHub — no account needed)
Invoke-WebRequest "https://github.com/snapdragon-toolchain/opencl-sdk/releases/download/v2.3.2/adreno-opencl-sdk-v2.3.2-arm64-wos.tar.xz" -OutFile opencl.tar.xz
tar -xf opencl.tar.xz -C C:\Qualcomm\OpenCL_SDK\2.3.2

# Hexagon SDK 6.4 CE (~900MB, from GitHub — no account needed)
Invoke-WebRequest "https://github.com/snapdragon-toolchain/hexagon-sdk/releases/download/v6.4.0.2/hexagon-sdk-v6.4.0.2-arm64-wos.tar.xz" -OutFile hexagon.tar.xz
tar -xf hexagon.tar.xz -C C:\Qualcomm\Hexagon_SDK

# Qualcomm Hexagon NPU Driver (v1.0.0.14+) — REQUIRES Qualcomm account
# Download from: https://softwarecenter.qualcomm.com/catalog/item/Qualcomm_HND
```

### 3. Enable TESTSIGNING + Create Certificate

The Hexagon NPU requires signed HTP driver libraries. On Windows, this means enabling test-signing mode.

> **WARNING:** This disables Secure Boot. Only do this on a development machine.

```powershell
# Enable test signing (admin PowerShell, requires reboot)
bcdedit /set TESTSIGNING ON

# Create a code signing certificate
$cert = New-SelfSignedCertificate -Subject "CN=GGML.HTP.v1" -Type CodeSigningCert `
    -CertStoreLocation "Cert:\CurrentUser\My" -KeyExportPolicy Exportable

# Export to PFX (no password)
$pfxPath = "$env:USERPROFILE\Certs\ggml-htp-v1.pfx"
New-Item -Path "$env:USERPROFILE\Certs" -ItemType Directory -Force
Export-PfxCertificate -Cert $cert -FilePath $pfxPath `
    -Password ([System.Security.SecureString]::new())

# Export CER and import to trust stores
Export-Certificate -Cert $cert -FilePath "$env:USERPROFILE\Certs\ggml-htp-v1.cer"

# Import to LocalMachine stores (needs admin)
Import-Certificate -FilePath "$env:USERPROFILE\Certs\ggml-htp-v1.cer" -CertStoreLocation "Cert:\LocalMachine\Root"
Import-Certificate -FilePath "$env:USERPROFILE\Certs\ggml-htp-v1.cer" -CertStoreLocation "Cert:\LocalMachine\TrustedPublisher"
```

### 4. Clone, Patch, and Build

```powershell
# Clone llama.cpp
git clone --depth 1 https://github.com/ggml-org/llama.cpp C:\github\llama.cpp
cd C:\github\llama.cpp

# Copy the CMake presets
cp docs/backend/snapdragon/CMakeUserPresets.json .

# Apply the DeltaNet kernel patch
git apply path\to\patches\npu-deltanet-patch.diff
cp path\to\kernel\gated-delta-net-ops.c ggml\src\ggml-hexagon\htp\

# Set environment
$env:PATH = "C:\LLVM\bin;" + $env:PATH
$env:OPENCL_SDK_ROOT = "C:\Qualcomm\OpenCL_SDK\2.3.2"
$env:HEXAGON_SDK_ROOT = "C:\Qualcomm\Hexagon_SDK\6.4.0.2"
$env:HEXAGON_TOOLS_ROOT = "C:\Qualcomm\Hexagon_SDK\6.4.0.2\tools\HEXAGON_Tools\19.0.04"
$env:HEXAGON_HTP_CERT = "$env:USERPROFILE\Certs\ggml-htp-v1.pfx"
$env:WINDOWS_SDK_BIN = "C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\arm64"

# Build
cmake --preset arm64-windows-snapdragon-release -B build-wos
cmake --build build-wos --config Release -j12
cmake --install build-wos --prefix pkg-snapdragon
```

### 5. Run

```powershell
$env:ADSP_LIBRARY_PATH = "C:\github\llama.cpp\pkg-snapdragon\lib"

# Start server (OpenAI-compatible API)
.\pkg-snapdragon\bin\llama-server.exe --no-mmap -m models\YOUR_MODEL.gguf -ngl 99 --host 127.0.0.1 --port 8080

# Test it
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":50}'
```

## Benchmark Results (Snapdragon X Elite, X1E80100)

### Qwen2.5 1.5B Q4_0 (Standard Transformer)

| Configuration | Prefill (t/s) | Decode (t/s) |
|---|---|---|
| GPU+NPU hybrid (ngl=99) | **180.77** | **4.62** |
| NPU forced (HTP0) | 59.73 | 17.09 |
| GPU forced (OpenCL) | 200.79 | 21.42 |

### Qwen3.5 0.8B Q4_0 (DeltaNet — uses our custom kernel)

| Configuration | Prefill (t/s) | Decode (t/s) |
|---|---|---|
| CPU optimized (ngl=0) | **795.10** | **64.43** |
| GPU+NPU hybrid (ngl=99) | 168.85 | 13.93 |
| NPU forced (HTP0) | 31.56 | 2.01 |

### Key Findings

- **Standard transformer models** (Qwen2.5, Llama, Phi) work well with the existing Hexagon backend
- **DeltaNet models** (Qwen3.5) now work on NPU thanks to our kernel, but are slower than CPU due to dispatch overhead
- **The Oryon CPU is exceptionally fast** — ARM NEON auto-vectorization makes it hard to beat for small models
- **NPU advantage is power efficiency**, not raw speed for sub-2B models
- **The dispatch overhead** (~50-100us per FastRPC call, ~230 calls per token) is the bottleneck, not compute

## Why NPU is Slower Than CPU (for now)

llama.cpp dispatches each operation individually to the DSP via FastRPC. For a 23-layer model:

```
Per token: ~230 FastRPC round-trips x ~75us each = ~17ms overhead
Actual compute: ~55ms
Total: ~72ms per token = ~14 t/s
```

Compare to CPU which operates directly on memory with zero dispatch overhead.

ONNX Runtime's QNN Execution Provider compiles the entire model graph into a single DSP dispatch, eliminating this overhead. However, ONNX has no operator for DeltaNet attention — so Qwen3.5 can't run that way either.

## What We Built

### DeltaNet Kernel (`kernel/gated-delta-net-ops.c`)

The first Hexagon NPU implementation of the Gated Delta Net attention mechanism. This is the recurrence at the heart of Qwen3.5:

```
For each token t, head h:
  1. Gate:    S *= exp(g)                    # decay state
  2. Delta:   delta = (v - S^T @ k) * beta   # compute update
  3. Update:  S += k * delta^T               # rank-1 state update
  4. Output:  out = S^T @ q * scale           # query the state
```

Implemented with HVX vector intrinsics:
- `hvx_dot_f32_uu` — vectorized dot product (32 floats/cycle)
- `hvx_mad_f32_uu` — vectorized multiply-add
- `hvx_mul_inplace_f32_uu` — vectorized element-wise multiply
- `hvx_scale_inplace_f32_u` — vectorized scalar broadcast multiply
- `hvx_exp_f32_uu` — vectorized exponential (polynomial approximation)

### Patch Details (`patches/npu-deltanet-patch.diff`)

Changes to llama.cpp's ggml-hexagon backend:
- **`htp-msg.h`** — Added `HTP_OP_GATED_DELTA_NET` to op enum, `src5` to request struct
- **`htp-ops.h`** — Added `src5` to ops context, declared `op_gated_delta_net`
- **`main.c`** — Added dispatch case and request processor for the new op
- **`ggml-hexagon.cpp`** — Added request init, dispatch, and `supports_op` for `GGML_OP_GATED_LINEAR_ATTN`
- **`CMakeLists.txt`** — Fixed Inf2Cat `/os:10_25H2_ARM64` to `10_GE_ARM64` (Windows SDK compatibility)
- **`htp/CMakeLists.txt`** — Added `gated-delta-net-ops.c` to skel build

## Troubleshooting

| Problem | Solution |
|---|---|
| `failed to dlsym dspqueue_create` | Install Hexagon NPU Driver v1.0.0.14+ from Qualcomm Software Center |
| `failed to open session 0 : error 0x80000406` | Set `ADSP_LIBRARY_PATH` to point to `pkg-snapdragon\lib` where `.so` files are |
| `Inf2Cat: Operating systems parameter invalid` | Already fixed in our patch (`10_GE_ARM64`) |
| `SignTool Error: PFX password not correct` | Re-export PFX with empty password (see setup script) |
| `ggml_backend_opencl_buffer_type_alloc_buffer: failed` | Add `-c 2048` to reduce context size |
| Build fails with MSVC errors | Ensure LLVM/Clang is on PATH — the Snapdragon preset requires Clang |
| NPU shows 0% in Task Manager | Reboot after enabling TESTSIGNING + installing NPU driver |

## Contributing

The DeltaNet kernel is functional but not fully optimized. Opportunities:
- **VTCM double-buffering** — stage state matrix tiles in scratchpad memory
- **Graph batching** — dispatch multiple ops in a single FastRPC call
- **HMX acceleration** — use the Hexagon Matrix eXtensions for the outer product
- **Upstream PR** — submit to [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)

## License

Same as llama.cpp — MIT License.

## Acknowledgments

- [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) — the inference engine
- [Qualcomm Snapdragon Toolchain](https://github.com/snapdragon-toolchain) — SDK packages
- The Hexagon backend contributors at Qualcomm who built the foundation this kernel extends
