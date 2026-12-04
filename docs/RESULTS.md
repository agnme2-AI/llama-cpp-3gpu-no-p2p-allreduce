# RESULTS — measured numbers (v0.9.5 fact sheet)

Every number below comes from the verified v0.9.5 fact sheet. `§8.x` cites its
research-log sections; `fact sheet §A–G` its summary sections. "NOT FOUND" =
not in the fact sheet (never guessed).

## 1. Decode — production (host-eager `INGRAPH=0` + MTP)

| Run | Config | Decode mean | Decode med | min / max | MTP acc | Ref |
|---|---|---|---|---|---|---|
| T24d (3h30m soak) | Q6_K_L, split 5,5,5, BF16 **off** | **43.13** (n=2134, p90 52.47) | **44.9** (min 30.6 / max 62.3) | 24.23 / 61.02 (mean stats) | 0.74 (n=309) | §8.60 |
| P2-4 B (hub phys0, CUDA 1,0,2) | Q6_K_L 5,5,5, BF16 on | — (4:00:20, 127 tasks, 1,148,197 tok) | **47.4** | 32.4 / 61.1 | 0.694 | §8.64 |
| P2-4 C (hub phys1, CUDA 0,1,2) | Q6_K_L 5,5,5, BF16 on | — (1:45:38, 128 tasks, 1,128,767 tok) | **46.9** | 32.5 / 60.9 | 0.736 | §8.64 |
| Post-cable | **Q8_0, split 4,5,5**, BF16 on, 330 tasks, ~9h soak | — | **40.49** | — | 0.731 | §8.65 |

- P2-4 A (hub phys0, CUDA 0,1,2): 7h52m, HW-only, server log lost → tps
  NOT FOUND (PCIe/temps clean). Verdict: B vs C <2% (noise) → hub position /
  CUDA order do not affect tps; no winner. P2-4 prefill min/med/max: B
  19.8/421.1/771.7, C 19.6/427.9/770.3 (§8.64).
- **CONFOUNDED (stated plainly):** the post-cable 40.49 med (−14.7% vs 47.44)
  is **not** a pure cable effect — on the same day the model changed
  Q6_K_L→Q8_0 (~+30% bytes, memory-bound) **and** the split changed
  5,5,5→4,5,5. The pure cable effect needs a Q6_K_L + 5,5,5 + new-cable
  control (TESTING.md test T7) (§8.65).
- MTP acceptance across runs: 0.74 (T24d, n=309) · 0.680 (P2-4 overall) ·
  0.694 (B) · 0.736 (C) · 0.76190→0.77983 (P2-1 F32→BF16) · 0.731 (post-cable,
  330 tasks) (fact sheet §A7).
- **MTP ≈ +30%:** MTP-off ≈ 33 t/s (T23b 32.73 host-eager, T23 33.36 in-graph,
  both short ctx) vs T24d 43.13 mean / 44.9 med with MTP on.

## 2. Decode — host-eager (`INGRAPH=0`), MTP off

| Run | ctx | t/s | Notes | Ref |
|---|---|---|---|---|
| T23b | short (9789-tok prompt; prefill 544.94) | 32.73 | 1666 tok | fact sheet §A5 |
| T20 | <50k | 30.93 | ctx buckets | fact sheet §A5 |
| T20 | 50–100k | 26.71 | | fact sheet §A5 |
| T20 | ≥100k | 23.55 | | fact sheet §A5 |
| T21 | 50–100k | 26.7 | **+48% vs stock butterfly 18.0** | §8.34 |
| T22 | — | spin=100ns fastest | 2000→20000 ns = −10.3% | fact sheet §A5 |

- T24d MTP-off run: **NOT FOUND** (no such run; nearest references are the
  rows above, §8.34/§8.46).
- Host dispatch cost: 128 AR/token × 121–183 µs = 15.5–23.4 ms/token
  (§8.33, feasibility doc).

## 3. Decode — in-graph (`INGRAPH=1`), MTP off **only**

> **Framing:** ingraph=1 was **only ever run MTP-off** (~21–33 t/s). In-graph
> AR is a **stability variant, not a speed lever** — host-eager MTP-off ≈
> in-graph MTP-off (T27b vs T20 ±1.3, noise), because the allreduce is a sync
> wait on the critical path, not host-dispatch-bound. **No ingraph=1 + MTP
> run exists** (§8.59 ranks it stage ④ "extreme/high-risk"; not executed in
> the stable v0.9.5 window).

| Run | Version | ctx | t/s | Notes | Ref |
|---|---|---|---|---|---|
| T23 run-3 | v0.4 | short | 33.36 | T17 33.07 ±3%; long ctx 28.58 @ 47k→74k; prefill 548.32/531.98 | §8.38 |
| T27b | v0.8 | short | 32.66 | | §8.46 |
| T27b | v0.8 | ~90k | 25.44 | prefill 495–507 @ 90–104k ctx | §8.46 |
| T27b | v0.8 | ~100k | 24.21 | vs T20 host-eager ±1.3 (noise, no regression) | §8.46 |
| T27b | v0.8 | 156k (peak ctx 156,344, truncated=0) | 22.35 | | §8.46 |
| T27d series | v0.8+ | mixed | **~21–33** | EFF_PCT / run dependent (feasibility doc) | fact sheet §A6 |
| T27d-3 | v0.8 (budget=2000) | — | steady 29.56 tg_3s pre-slowdown | progressive slowdown → silent death | §8.48 |
| T27d-4a | v0.9.3 (8h05m, 39 req, EFF_PCT=100) | — | tg_3s min 18.15, pre-death 23.08 | real AR stall, exit 70 | §8.54 |
| T27d-4c | v0.9.4 (EFF_PCT=90) | — | ~21 | dual crash 15.27/7.08 min, stage=FORWARD, 2022 ms | §8.56 |

## 4. Prefill

**T24d F32 baseline** (INGRAPH=0 + MTP, Q6_K_L 5,5,5, batch 256, ctx 180224,
3h30m, 309 tasks / 1.97M tok; §8.60):
- mean **272.49 t/s** (n=309, min 20.42 / max 492.16 — mixed buckets)
- steady-state large prompt ≈ **489 t/s** (task 0 ~26k tok, batch 256 /
  ubatch 512)
- bucket med (new tok): **<100 = 46.04 / 100–999 = 265.62 / 1000–4999 =
  379.14 / ≥5000 = 414.27 t/s**

**BF16 prefill wire** (v0.9.5, `GGML_CUDA_AR_BF16_PREFILL=1`, F32 accum):

| Test | Config | F32 | BF16 | Δ | Ref |
|---|---|---|---|---|---|
| P2-1 A/B | 9789-tok prompt, batch 256, short ctx, sole variable BF16 | 475.89 | **727.05** | **+52.8%** (time −34.5%) | §8.62 |
| P2-3 task 0 | 9919 tok | 542.85 | 810.24 | +49.3% | §8.63 |
| P2-4 soak, ≥5000 tok | daily load | 414.27 | 641.2 | +54.8% | §8.64 |
| P2-4 soak, 1000–4999 | daily load | 379.14 | 541.7 | +43.1% | §8.64 |
| P2-4 soak, 100–999 | daily load | 265.62 | 345.1 | +30.0% | §8.64 |
| P2-4 soak, <100 | daily load | 46.04 | 87.8 | +90.8% (noise) | §8.64 |

- Decode is **unaffected** by BF16 (decode AR <1 MB stays F32): 44.9 (F32) /
  47.4 / 46.9 (BF16) med ≈ same (§8.64); P2-1 decode 64.99→66.01 (+1.6%),
  acceptance 0.76190→0.77983 (§8.62).
- Wire model (**estimate, not measured**): per (layer, ubatch) AR 512×5120 —
  F32 10.5 MB → BF16 5.25 MB (§8.61(4)).

## 5. Quality

- **P2-3 verifiable A/B** (greedy, temp 0, top-k 1, MTP off, 3 verifiable
  Q&A): **3/3 answers identical → PASS, no capability regression, no
  hallucination** (§8.63):
  - fact: Armstrong & Aldrin / 1969-07-16
  - math: 4575 kg
  - code: `count_vowels('AeIoU')==5`
- BF16 wire ≈ 0.4% perturbation (F32 accum keeps accuracy); differences are
  surface style, not answers (§8.62/§8.63).
- MTP acceptance (section 1): 0.680–0.78 across runs.
- **KLD / PPL / top-1: NOT MEASURED** in the original project (no such metrics
  in the logs). They are part of the **user test protocol** → TESTING.md T5.
- In-graph canary (T25a-1, v0.5+): idle→resume dump of host-mapped
  gen_ctr/arrival — a sync diagnostic, **not** a quality metric (§8.41).

## 6. Stability

- **v0.9.5: four soak groups all-green** — P2-4 A/B/C + T24d: watchdog 0
  fire, no NaN / hang / crash (§8.64). **Stable since 2026-11-05.**
- VRAM: steady **~10.2–12.6 GB/card** (T27a: G1 12.4 / G2 10.5 / G3 10.8);
  peak **~13.3–14.6 GB < 16 GB** (T27d(2) 13,283 MB; T24d ~14.2–14.6 GB);
  no OOM. GPU0 = display card, Win11 desktop idle VRAM baseline ~2.7 GB
  (fact sheet §F).

## 7. PCIe / cable (GPU1 riser)

**Before (chronic, localized to phys-GPU1 on the riser; §8.56–§8.60):**

| Counter | Value |
|---|---|
| NAKrecv | **65535** — 16-bit counter **saturated**, 100% of samples, saturated at **row 0** = load-independent |
| Replay | ~123/s (~4M cumulative) |
| Recovery | ~2560/s (~83M cumulative) |
| Reproduction | **14/14 runs, including a pure-stock build** (B11887, no custom AR) → hardware signal integrity, not code; hub swap = same crash class (§8.58) |
| Impact | in-graph AR crashes (T27d series, exit 70, GPU1/2 spin sm→100) + silent death (T27d-3) + 3-GPU butterfly Recovery storm (~73/s, 257k) vs 2-GPU near-zero (+152/6.7 min) (§8.47–§8.49, §8.58) |

**After (cable replaced 2026-11-11; ~9h soak, Q8_0/4,5,5/BF16 on/MTP on,
330 tasks; §8.65):**

| Metric | Before | After |
|---|---|---|
| NAKrecv | 65535 (saturated) | **0** (3 blk, min=max=0) |
| Replay | ~123/s | **0** |
| Recovery | ~2560/s | 490/140/129 = **0.015/s (↓170,000×)** |
| dmon pci_errs | elevated | 0 (all 3 GPUs) |
| Link | Gen4 16 GT/s flapping (crash window: 16.0→2.5 GT/s, Gen4→Gen1) | Gen4 16 GT/s stable |
| Prefill t/s | — | **flat ±10%** (buckets −5.6% / +1.1% / −7.8%) |
| Decode med t/s | 47.44 | 40.49 (−14.7%) — **CONFOUNDED**: same-day model Q6_K_L→Q8_0 (+~30% bytes) + split 5,5,5→4,5,5; **not** a cable effect |

## 8. Not recorded / NOT FOUND

- T24d MTP-off run: NOT FOUND (nearest: T21 26.7 host-eager 50–100k; T27b
  22.35–32.66 in-graph).
- ingraph=1 + MTP-on run: NOT FOUND (by design — §8.59 stage ④).
- P2-4 A tps: NOT FOUND (server log lost).
- **CPU model / RAM size: not recorded** (AMD platform, VEN_1022 root port,
  8 CCD, load ~3701 MHz only) → reader-fillable in TESTING.md.
- KLD / PPL / top-1: not measured.
