# JOURNEY — v0.4 → v0.9.5 (process narrative)

**Goal:** make 3× RTX 5060 Ti (no P2P, no NVLink, PCIe 4.0 x8) run a 27B dense
model (Qwen3.8-27B, 64 layers, hidden 5120, ctx 180224) via a custom
hub-and-spoke 2-round **N=3 AllReduce** replacing llama.cpp's stock butterfly —
and make it **stable**. Base: llama.cpp b11887 (`6050b467c`), fork branch
`ar-dev`, release tag v0.9.5 (`37b58b2a4`).

All numbers come from the verified v0.9.5 fact sheet; `§8.x` cites its
research-log sections, `fact sheet §A/§B/...` its summary sections.

## v0.4 — first in-graph PASS (2026-10-31)
- **Result:** in-graph decode AR first PASS — T23 run-3 **33.36 t/s** (T17
  33.07, ±3%), long ctx 28.58 @ 47k→74k, prefill 548.32/531.98 t/s (§8.38).
- **Fix:** position key = `(data, ne, rank)` composite; in-graph position
  budget `MAX_POS` raised 256→512 (§8.37).

## v0.5 — `///` garbage (2026-10-31)
- **Problem:** T24a decode produced `///` garbage.
- **Discovery:** garbage is **in-graph-only** (INGRAPH=0 clean) and
  **idle→resume-gated, sticky** (process restart required), no E lines — a
  re-capture desync symptom (§8.40).
- **Fix:** VERIFY canary added (idle→resume dump of host-mapped gen_ctr/
  arrival, zero GPU calls); T24b with INGRAPH=0 confirmed clean (§8.41).

## v0.6 — re-capture desync proven (2026-11-01)
- **Problem:** T25a-2 died at ~3h43m, exit 70 (gap ≈515 ms ≈ 500 ms watchdog
  budget).
- **Discovery:** **10,085 graph re-captures** during the run; gen_ctr
  desynced across ranks (23,791 → 12,116,951, then 0/min) — hypothesis H2
  confirmed: re-capture invalidates the raw-tensor position key → position
  drift (§8.41/§8.42).
- **Fix:** diagnostics only — VERIFY_DUMP_CAP 6→100000 + EVICT re-capture hook.

## v0.7 — `cgraph_ptr` (fixed one bug, added another) (2026-11-01)
- **Fix attempt:** use the CUDA graph pointer (`cgraph_ptr`) as the stable
  logical AR id — re-capture-safe by construction.
- **New bug:** the in-graph gate was **ne-blind** → a shape mismatch skipped
  the bake → garbage decode (T26a stable, positions bounded, wrong output)
  (§8.43/§8.44).

## v0.8 — root fix (2026-11-02)
- **Fix:** composite key **`(cgraph_ptr, ne)`** — stable across re-captures
  **and** shape-sensitive → desync root-caused (§8.45).
- **Result:** T27a/b/c PASS; **T27d 2h28m clean**, npos bounded at 512, main
  path 100% in-graph (§8.46).
- **Residual:** T27d(2) 24h soak died at 1h07m, exit 70 — gap 523.63 ms ≈ 500
  ms budget: a **transient stall >500 ms, not desync** → `SPIN_BUDGET` 2000 ms
  for soaks (§8.47).

## v0.9 — silent death → global watchdog (2026-11-02)
- **Problem:** T27d-3 **silent death** — progressive slowdown → hang, no
  watchdog (none existed yet), no E lines, no TDR (96 s), no CUDA error, no
  OOM; process died ~55 s after the hang. Crash window showed **PCIe 16.0→2.5
  GT/s flapping** (Gen4→Gen1, 6.4× bandwidth drop) (§8.48/§8.49).
- **Fix:** global **heartbeat watchdog** + stage detection + `EFF_PCT`
  throttle (simulate PCIe degradation / bisect) + PCIe link monitor (§8.50).

## v0.9.1 — watchdog false-fires, Fix A & C (2026-11-02)
- **Problem:** startup **idle** false-fires at ~18.968 s / ~22.059 s (commit
  `d7aa9e44b`).
- **Fix:** **A** — heartbeat armed only after the capture decision (gate
  `mode!=1`); **C** — log before terminate + `fflush` (§8.51).

## v0.9.2 — first-request false-fire (2026-11-02)
- **Problem:** first-request false-fire ~29 ms — heartbeat 89 s stale during
  eager warmup (commit `f805a7e83`).
- **Fix:** `GGML_CUDA_AR_ACTIVE` server env bridge — `llama-server` process()
  sets it on the active generation, gating the heartbeat (§8.52).

## v0.9.3 — false-fires eliminated (2026-11-02)
- **Fix:** baseline `s_active_start_ms = max(hb, active_start)` (commit
  `47177af9e`) → false-fires gone (§8.53).
- **Result:** T27d-4a 8h05m run's exit 70 (tg_3s min 18.15, pre-death 23.08)
  was a **real** AR stall, not a watchdog artifact (§8.54).

## v0.9.4 — crash persistence (2026-11-03)
- **Fix:** `ar_watchdog_crash.txt` — watchdog state persisted across
  `_exit(70)` for post-mortem.
- **Result:** T27d-4c (EFF_PCT=90, ~21 t/s) dual crash at 15.27/7.08 min,
  stage=FORWARD, 2022 ms counted — the watchdog now catches **and records**
  (§8.55/§8.56).

## v0.9.5 — BF16 prefill wire (2026-11-04)
- **Fix:** BF16 AR wire for prefill (`GGML_CUDA_AR_BF16_PREFILL`, default 0,
  ≥1 MB routing; decode stays F32; F32 accumulation keeps accuracy) —
  allreduce.cu +355 lines, commit `37b58b2a4` (§8.62).
- **Result:** P2-1 A/B **475.89→727.05 t/s (+52.8%)** on a 9789-tok prompt;
  P2-3 quality PASS (3/3 answers identical); P2-4 soak PASS (§8.62–§8.64).

## 2026-11-05 — release baseline
- P2-4 hub-swap A/B/C + T24d: **four soak groups all-green** — watchdog 0
  fire, no NaN / hang / crash (§8.64). **Stable since 2026-11-05.** Hub
  position / CUDA order showed <2% difference (noise) → no "winner" (§8.64).

## 2026-11-11 — cable replaced
- GPU1 riser/extension cable replaced → chronic PCIe link errors eliminated:
  NAKrecv 65535→0, Recovery ↓170,000×, prefill flat ±10% (§8.65). Post-cable
  decode 40.49 med is **confounded** (same-day model Q6_K_L→Q8_0 and split
  5,5,5→4,5,5) — see RESULTS.md.

## Key decisions
1. **Production decode = host-eager (`INGRAPH=0`) + MTP.** In-graph AR + a
   degraded riser cable = position/graph alignment race → crash (exit 70);
   host-eager has no baked graph, so NAKs are just retransmits and the
   host-side timeout is recoverable (PITFALLS.md #8, §8.58).
2. **BF16 prefill wire (v0.9.5).** Halving the wire bytes (512×5120 per
   (layer, ubatch): F32 10.5 MB → BF16 5.25 MB, estimate §8.61(4)) cut AR
   transfer time → **+52.8%** prefill; decode AR (<1 MB) is unaffected.
3. **MTP is the decode lever.** MTP-off ≈ 33 t/s vs MTP-on 43.13 mean / 44.9
   med (T24d) → **MTP ≈ +30%**. In-graph AR is a *stability* variant, not a
   speed lever: every in-graph run is MTP-off (~21–33 t/s) and **no
   ingraph=1 + MTP run exists** — §8.59 ranks it stage ④ "extreme/high-risk",
   never executed in the stable v0.9.5 window.
