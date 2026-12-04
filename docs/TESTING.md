# TESTING — user-in-the-loop test protocol

## Why you must run these
The numbers in RESULTS.md were measured on **one specific rig** (3× RTX 5060
Ti 16 GB, PCIe 4.0 x8 ×3, one GPU on a riser cable, Win11 WDDM,
`TdrDelay=96 s`). Decode/prefill throughput, PCIe error behavior, and
stability are all **rig-specific**. This is explicit project policy: **the
dev loop is closed by user test reports** — run the matrix below and report
back. Your report is the strongest new evidence this release will get.

Reference configuration used for the original numbers (fact sheet §E/§F):
- model: Qwen3.8-27B dense (bartowski), 64 main layers + MTP head, hidden
  5120
- launch: `--n-gpu-layers 66 --split-mode tensor --tensor-split 4,5,5`
  (pre-cable: 5,5,5) `--ctx-size 180224 --cache-type-k/v q8_0 --parallel 1`
  `--batch-size 256 --threads 4 --flash-attn on --spec-type draft-mtp --draft 4`
- env: `GGML_CUDA_AR3=1` (default), `GGML_CUDA_AR_INGRAPH=0` (production),
  `GGML_CUDA_AR_BF16_PREFILL=1` (recommended, v0.9.5)

## Test matrix (full scope)

### T1 — 180K prefill (speed + no-crash)
- **Run:** one ~180k-token prompt (ctx 180224, batch 256, ubatch ≤ 2048).
- **Flags/env:** production flags above; `GGML_CUDA_AR_BF16_PREFILL=1`.
- **Record:** prefill t/s (per task); any crash / hang / watchdog fire.
- **Pass:** completes, no watchdog fire, no exit 70.

### T2 — Decode MTP on/off
- **Run:** identical session twice: with `--spec-type draft-mtp --draft 4`
  (MTP on) and without (MTP off).
- **Record:** tg t/s (mean/med) + MTP acceptance (on run).
- **Expect:** MTP on ≈ **+30%** over off (original: 43.13 mean / 44.9 med on
  vs ≈ 33 t/s off, short ctx — T24d/T23b).

### T3 — ingraph on/off (stability variant)
- **Run:** `GGML_CUDA_AR_INGRAPH=1` vs `GGML_CUDA_AR_INGRAPH=0`, **both MTP
  off** (project convention — no ingraph=1+MTP run was ever made; §8.59
  ranks it stage ④ "extreme/high-risk").
- **Record:** tg t/s + stability (crash / exit 70 / watchdog fires).
- **Expect:** ≈ host-eager MTP-off, **not faster** — in-graph AR is a
  stability variant; the allreduce is a sync wait, not host-dispatch-bound.

### T4 — 24 h soak
- **Run:** continuous mixed load (varied prompt lengths) for 24 h; soak env:
  `GGML_CUDA_AR_SPIN_BUDGET_MS=20000`,
  `GGML_CUDA_AR_HEARTBEAT_BUDGET_MS=20000`.
- **Record:** watchdog fires, NaN, hang, crash, VRAM trend, PCIe counters
  (NAKrecv/Replay/Recovery row 0 + totals).
- **Pass:** 0 fires, no NaN / hang / crash, VRAM bounded (original: steady
  ~10.2–12.6 GB/card, peak ~13.3–14.6 GB < 16 GB, no OOM).

### T5 — Quality: top-1 / KLD / PPL (the strongest new evidence)
- **Run:** top-1 agreement, KLD, and/or PPL vs a reference: a single-GPU run
  of the same model/quant (no AR) or a known-correct output set.
- **Record:** top-1 %, KLD, PPL, with the reference config stated.
- **Note:** **NOT measured in the original project** — the only quality check
  was the P2-3 verifiable-answer A/B (3/3 PASS; fact sheet §A7). This test is
  where your report adds the strongest new evidence for the release.

### T6 — Prefill soak
- **Run:** sustained large-prompt prefill (e.g., repeated ~20–30k-token
  prompts) over several hours.
- **Record:** prefill t/s per run, bucketed by token count.
- **Pass:** no decay over time (original steady state ≈ 489 t/s on a ~26k-tok
  task, T24d).

### T7 — Cable / PCIe comparison (isolates the PURE cable effect)
- **Run:** identical model/quant/split/flags, twice: with a **known-good Gen4
  riser** (or direct connection) vs the stock/longer cable.
- **Record:** PCIe `NAKrecv / Replay / Recovery` (row 0 + rates) + prefill /
  decode t/s.
- **Why:** the original post-cable decode number (40.49 med) was
  **confounded** — the same day the model changed Q6_K_L→Q8_0 (~+30% bytes,
  memory-bound) **and** the split changed 5,5,5→4,5,5. Only a same-config
  before/after isolates the cable's effect.
- **Expect:** with the good cable, row-0 NAKrecv/Replay ≈ 0 (original
  post-replacement: NAKrecv 65535→0, Recovery ↓170,000×, prefill flat ±10%).

## Report template

Copy into a GitHub issue on this repo:

```
## Test report — <your rig, one line>

### Hardware
- GPUs (×3): <model, VRAM>
- PCIe per GPU: <gen × lane, e.g. 4.0 x8>
- Riser: <type/length, which GPU(s) on riser vs direct>
- CPU model: <not recorded in the original project — fill in>
- RAM: <not recorded in the original project — fill in>
- OS: <e.g. Windows 11 WDDM>
- TdrDelay: <s>

### Model
- Name: <e.g. Qwen3.8-27B (bartowski)>
- Quant: <e.g. Q6_K_L / Q8_0>
- ctx-size: <e.g. 180224>
- tensor-split: <e.g. 4,5,5>
- n-gpu-layers: <e.g. 66>
- KV type: <e.g. q8_0>
- MTP: <draft N / off>

### Results
| Test | Result | Notes |
|---|---|---|
| T1 180K prefill t/s | | crash/hang: |
| T2 decode MTP off / on t/s | | acceptance: |
| T3 ingraph 1 / 0 t/s (MTP off) | | stability: |
| T4 24h soak | | fires/NaN/hang/crash: |
| T5 top-1 / KLD / PPL | | vs reference: |
| T6 prefill soak t/s (first → last) | | |
| T7 cable/PCIe before → after | | NAKrecv/Replay/Recovery row 0: |

### Anomalies / notes
<free text>
```

## How to submit
Open a **GitHub issue** on this repo with the filled template (one issue per
rig; multiple rigs welcome). The fields above are all that is required — no
file paths or private details needed.
