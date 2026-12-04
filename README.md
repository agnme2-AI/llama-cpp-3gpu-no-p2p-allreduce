# llama.cpp 3× GPU No-P2P Custom AllReduce (N=3)

Run a **27B dense model across 3× RTX 5060 Ti** (no peer-to-peer, no NVLink, PCIe 4.0 x8) on **Windows WDDM** using a **custom host-pinned fused N=3 AllReduce** that replaces llama.cpp's stock butterfly. Release baseline **v0.9.5**, stable since **2026-11-05**.

> **Attribution** — All customization and completion of this project was done by **Qwen3.8-27B**. This repo publishes the results, process, and key lessons for reference. It deliberately includes **tests you must run and report back** to complete the development loop → [docs/TESTING.md](docs/TESTING.md).
>
> **License** — MIT (custom AR code). Based on [llama.cpp](https://github.com/ggml-org/llama.cpp) **b11887** (MIT), base commit `6050b467c`.

## Why this exists — N=3 has zero prior art

Every major distributed-inference stack targets powers of two — 2, 4, 8, 16 (NCCL, llama.cpp's built-in butterfly, the NInfer work). **N=3 (three consumer GPUs) has no prior art**: no fused N=3 allreduce, no host-pinned 3-way ring anywhere in the ecosystem. llama.cpp / Strata / Basalt all *avoid* dense tensor-parallel on consumer cards. This project fills that specific gap: a hub-and-spoke, 2-round, N=3 allreduce that runs a 27B model on 3× 5060 Ti with **no P2P**.

## Results (headline, v0.9.5)

| Metric (this rig, v0.9.5) | Value |
|---|---|
| Decode, MTP off, host-eager (50–100k ctx) | 26.7 t/s (**+48% vs stock butterfly 18.0 t/s**) |
| Decode, MTP on, host-eager (production, 180k ctx, 3.5 h soak) | **43.13 mean / 44.9 med t/s** (MTP off ≈ 33 → **MTP = +30%**) |
| Prefill, 9.8k tok — F32 wire → **BF16 wire** (v0.9.5) | 475.89 → **727.05 t/s (+52.8%)** |
| Stability (v0.9.5, 4 soak groups) | watchdog 0 fire · no NaN / hang / crash · stable since 2026-11-05 |

> **Stock (pre-project) baseline** on this rig/model: decode ~18 t/s (butterfly, 50–100k ctx). The custom N=3 AR is what makes 3× 5060 Ti viable for a 27B dense model.

**The two decode numbers, made explicit:**
- **`ingraph=0` + MTP (production)** = host-eager + MTP: 43.13 mean / 44.9 med t/s (Q6_K_L, split 5,5,5); 47.4 / 46.9 med (P2-4, BF16 on); 40.49 med (post-cable, Q8_0, split 4,5,5).
- **`ingraph=1` (in-graph AR)** was only ever run **MTP-off**: ~21–33 t/s. In-graph AR is a **stability variant, not a speed lever** — host-eager MTP-off ≈ in-graph MTP-off, because the allreduce is a *sync wait* on the critical path, not host-dispatch-bound. Production runs **host-eager** because in-graph AR + a degraded riser cable = crash (exit 70). → [docs/PITFALLS.md](docs/PITFALLS.md)

## Hardware
- 3× **NVIDIA RTX 5060 Ti 16 GB** (sm_120, Blackwell) — **no P2P, no NVLink, PCIe 4.0 x8 ×3**
- **Windows 11 WDDM** (local `TdrDelay = 96 s`)
- **phys-GPU1 on a PCIe riser / extension cable** (mid-slot); GPU0 / GPU2 direct
- AMD platform (8 CCD); exact CPU model / RAM → fill in your [test report](docs/TESTING.md)
- VRAM: steady ~10.2–12.6 GB/card, peak ~13.3–14.6 GB < 16 GB (no OOM)

## The cable discovery
- Chronic PCIe **signal-integrity fault** on GPU1's riser cable: `NAKrecv = 65535` (16-bit counter saturated, **load-independent, present from row 0**). Reproduced in **14/14 runs including a pure-stock build** → hardware, not code.
- Under **in-graph** AR the NAKs caused position/graph alignment races → crash (exit 70). Under **host-eager** AR the NAKs are just retransmitted (link stays up) → stable.
- **Replacing the cable (2026-11-11): `NAKrecv 65535 → 0`, Recovery ↓170,000× (≈2560/s → 0.015/s), prefill flat.**
- **Lesson:** a bad extension/riser cable degrades 3-GPU AR stability. Before blaming code, check the PCIe `NAKrecv / Replay / Recovery` counters (row-0 saturation = load-independent = physical).

## Process (v0.6 → v0.9.5)

| Version | Date | What it fixed / added |
|---|---|---|
| v0.4 | 2026-10-31 | in-graph AR first PASS (33.36 t/s); position key = (data, ne, rank) |
| v0.6 | 2026-11-01 | re-capture desync found (10,085 re-captures → position drift) |
| v0.7 | 2026-11-01 | `cgraph_ptr` stable logical AR id (re-capture-safe) |
| v0.8 | 2026-11-02 | `(cgraph_ptr, ne)` composite key → **root fix** for desync |
| v0.9 | 2026-11-02 | silent-death + PCIe flapping → global heartbeat watchdog |
| v0.9.1 | 2026-11-02 | watchdog Fix A/C (capture-gated heartbeat, log-before-terminate) |
| v0.9.2 | 2026-11-02 | `GGML_CUDA_AR_ACTIVE` server env bridge (first-request false-fire) |
| v0.9.3 | 2026-11-02 | `s_active_start_ms = max(hb, active_start)` baseline → false-fires eliminated |
| v0.9.4 | 2026-11-03 | `ar_watchdog_crash.txt` crash persistence |
| v0.9.5 | 2026-11-04 | **BF16 prefill wire** (`GGML_CUDA_AR_BF16_PREFILL`, +52.8%) |
| baseline | 2026-11-05 | 4 soak groups all-green (watchdog 0 fire, no NaN/hang/crash) |

Full detail + rationale: [docs/JOURNEY.md](docs/JOURNEY.md).

## Key thresholds

| Parameter | Value | Notes |
|---|---|---|
| BF16 prefill routing | ≥ 1 MB | `< 1 MB` stays F32 (decode AR is always F32) |
| in-graph decode ne cap | 40,960 elems | larger prefill AR stays host-eager |
| in-graph position budget | 512 | exhausted → safe fallback to host-eager |
| host watchdog spin budget | 500 ms (soak 20,000 ms) | `_exit(70)` on hang |
| heartbeat budget | 5,000 ms (soak 20,000 ms) | v0.9+ |
| AR pool size | 16 | upstream = 2 |
| decode wire / slot | 81,920 B | max_tok 8 × 5120 × 2 B |
| prefill ubatch cap | 2048 | CE slab 20,971,520 B |

## Testing protocol — you must run and report

This is a **user-in-the-loop** release. The numbers above were measured on one specific rig; the dev loop is completed by *you* running the protocol and reporting results. **Full protocol + report template:** [docs/TESTING.md](docs/TESTING.md).

**Full scope (chosen):** 180K prefill (speed + no-crash) · decode MTP on/off · `ingraph` on/off · 24 h soak · **quality** (top-1 / KLD / PPL) · prefill soak · **cable / PCIe comparison** (with vs without a known-good Gen4 riser).

## Files
- `3gpu-no-p2p-allreduce_v0.9.5.patch` — unified patch (5 files; `git apply` to b11887)
- `allreduce.cu` / `allreduce.cuh` — the custom N=3 AR, standalone for reading
- `BUILD.md` — build + run
- `docs/JOURNEY.md` · `docs/RESULTS.md` · `docs/PITFALLS.md` · `docs/TESTING.md`
- `LICENSE` — MIT

## Build & run (quick)
```powershell
# build (sm_120 for 5060 Ti Blackwell)
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DGGML_CUDA_FA=ON -DGGML_CUDA_GRAPHS=ON -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build --config Release -j
# run (production: host-eager + MTP + BF16 prefill)
$env:GGML_CUDA_AR_BF16_PREFILL="1"
.\build\bin\Release\llama-server.exe -m "<model>.gguf" --n-gpu-layers 66 --split-mode tensor `
  --tensor-split 4,5,5 --ctx-size 180224 --cache-type-k/v q8_0 --parallel 1 --batch-size 256 `
  --threads 4 --flash-attn on --spec-type draft-mtp --draft 4
```
Full options + env flags: [BUILD.md](BUILD.md).

