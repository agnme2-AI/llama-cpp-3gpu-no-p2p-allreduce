# Build & Run

## Prerequisites
- Windows 10/11, Visual Studio 2022 (C++ + CUDA), CMake ≥ 3.24, Ninja
- 3× NVIDIA RTX 5060 Ti 16 GB (sm_120, Blackwell) — or any 3-GPU rig you want to test
- A checkout of [llama.cpp](https://github.com/ggml-org/llama.cpp) at **b11887** (base commit `6050b467c`)

## 1. Apply the patch
```powershell
git clone https://github.com/ggml-org/llama.cpp llama.cpp-b11887
cd llama.cpp-b11887
git checkout 6050b467c                 # b11887
git apply <path>\3gpu-no-p2p-allreduce_v0.9.5.patch
```
The patch touches 5 files: `ggml/src/ggml-cuda/allreduce.cu` (new), `allreduce.cuh` (new), `fattn.cu`, `ggml-cuda.cu`, `tools/server/server-context.cpp`. The two `allreduce.*` files are also provided standalone for reading.

## 2. Build (sm_120)
```powershell
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DGGML_CUDA=ON -DGGML_CUDA_FA=ON -DGGML_CUDA_GRAPHS=ON `
  -DCMAKE_CUDA_ARCHITECTURES=120 `
  -DGGML_CUDA_FA_QUANTS="q8_0-q8_0"
cmake --build build --config Release -j
```
- `CMAKE_CUDA_ARCHITECTURES=120` = 5060 Ti (Blackwell sm_120). Change for other GPUs.
- `-DGGML_CUDA_FA_QUANTS="q8_0-q8_0"` restricts flash-attention to f16-f16 (always built) + q8_0-q8_0 — matches the q8_0 KV cache and cuts compile time.
- Do **not** enable NCCL (no NVLink; the built-in AR is the correct path, and NCCL is a no-op on Windows).

## 3. Run (production: host-eager + MTP + BF16 prefill)
```powershell
$env:GGML_CUDA_AR3="1"                  # enable custom N=3 AR (default 1)
$env:GGML_CUDA_AR_INGRAPH="0"           # host-eager (production); 1 = in-graph AR
$env:GGML_CUDA_AR_BF16_PREFILL="1"      # v0.9.5: prefill AR >= 1MB over BF16 wire
$env:GGML_CUDA_AR_SPIN_BUDGET_MS="500"  # host hang watchdog (default 500)
.\build\bin\Release\llama-server.exe -m "<model>.gguf" `
  --n-gpu-layers 66 --split-mode tensor --tensor-split 4,5,5 `
  --ctx-size 180224 --cache-type-k/v q8_0 --parallel 1 --batch-size 256 `
  --threads 4 --flash-attn on --spec-type draft-mtp --draft 4
```
- `--tensor-split 4,5,5` = the post-cable split (pre-cable was 5,5,5). Tune to your 3-GPU VRAM.
- `--n-gpu-layers 66` = all 64 main layers + MTP head offloaded (Qwen3.8-27B).
- The KV cache must be **q8_0** (the custom build's flash-attention only compiles the q8_0-q8_0 + f16-f16 combos).

## Env flags (all `GGML_`-prefixed, read by the AR layer)
| Flag | Default | Meaning |
|---|---|---|
| `GGML_CUDA_AR3` | 1 | 1 = custom N=3 AR; 0 = upstream butterfly |
| `GGML_CUDA_AR_INGRAPH` | 0 | 1 = bake decode AR into the captured CUDA graph; 0 = host-eager |
| `GGML_CUDA_AR_BF16_PREFILL` | 0 | 1 = prefill AR ≥1MB over BF16 wire (decode always F32) |
| `GGML_CUDA_AR_SPIN_BUDGET_MS` | 500 | host hang-watchdog timeout (0 = off; soak 20000) |
| `GGML_CUDA_AR_HEARTBEAT_BUDGET_MS` | 5000 | global heartbeat watchdog (v0.9+; soak 20000) |
| `GGML_CUDA_AR_SPIN_NS` | 100 | kernel `__nanosleep` spin interval (100/200/500 measured insensitive) |
| `GGML_CUDA_AR_HANG_EXIT` | 1 | 1 = watchdog `_exit(70)`; 0 = log only |
| `GGML_CUDA_AR_EFF_PCT` | 100 | throttle for PCIe-degradation experiments (e.g. 90) |
| `GGML_CUDA_AR_INGRAPH_VERIFY` | 0 | 1 = in-graph sync canary (zero cost when off) |

See [docs/JOURNEY.md](docs/JOURNEY.md) for why each exists.
