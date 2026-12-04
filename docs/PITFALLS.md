# PITFALLS — gotchas (symptom → root cause → fix/lesson)

The 8 highest-value lessons from v0.4 → v0.9.5 (3× RTX 5060 Ti, no P2P,
Win11 WDDM). `§8.x` cites the verified v0.9.5 fact sheet's research-log
sections.

## 1. WDDM Write-Combining: kernel→host writes are not visible
- **Symptom:** kernel-side hang detection never fired: hundreds of "fake-hang"
  ARs (spin=100 ns, ~3 s) while the host's 20 ms poll of the mapped-pinned
  `hang_word` **zero-fired** (§8.12/§8.23).
- **Root cause:** under Windows WDDM, kernel→host writes to mapped pinned
  memory go through **write-combining** and are not reliably visible to the
  host CPU. device→device (arrival token) is fine; host visibility is the
  broken direction. Kernel-side hang detection is **unreliable under WDDM**.
- **Fix or lesson:** move hang detection to the **host side**: `eventRecord`
  after the AR kernel launch + 20 ms `cudaEventQuery` polling, **500 ms
  budget, `_exit(70)`** on miss; kernel spin left unbounded. The 500 ms
  budget is the only fast guard on this rig — see pitfall 3.

## 2. CUDA graph re-capture invalidates raw-pointer position keys
- **Symptom:** in-graph decode garbage (`///`, T24a — in-graph-only,
  idle→resume-gated, sticky) and AR spin deadlocks → exit 70 (T25a-2: ~3h43m,
  gap ≈515 ms) (§8.40–§8.45).
- **Root cause:** the in-graph position key was the **raw tensor pointer**,
  assumed stable across graph replays. llama.cpp re-captures graphs often
  (`ggml-cuda.cu`) → a new pointer each time → position accumulation (npos
  3→12) → gen_ctr/arrival desync across rank/position → AR spin deadlock.
  T25a-2 logged **10,085 re-captures**.
- **Fix or lesson:** v0.7's `cgraph_ptr` (CUDA graph pointer) was
  re-capture-safe but introduced a new bug — the gate was **ne-blind**, so a
  shape mismatch skipped the bake → garbage decode. **Root fix = v0.8
  composite key `(cgraph_ptr, ne)`**: stable across re-captures **and**
  shape-sensitive; T27d 2h28m clean, main path 100% in-graph (§8.45/§8.46).
  Lesson: never key identity on a raw tensor pointer across graph replays.

## 3. TDR is not a watchdog (TdrDelay = 96 s)
- **Symptom:** the design assumed WDDM's default **2 s** TDR would catch hung
  kernels. It never did (§8.12/§8.47).
- **Root cause:** this rig runs `TdrDelay = 96 s` (TdrLevel 3, no per-GPU
  override). A 96 s TDR cannot catch a slow heartbeat-missing stall — proven
  by the T27d-3 silent death (pitfall 6).
- **Fix or lesson:** the **500 ms host watchdog** (pitfall 1) is the only
  fast guard. Do not count on TDR for hang detection under WDDM with a long
  TdrDelay.

## 4. By-value array kernel parameters decay to pointers
- **Symptom:** deterministic IMA (invalid memory access) crash on the first
  test — with MTP on **and** off (§8.24).
- **Root cause:** `int host_off[12]` passed to a `__global__` kernel **decays
  to a pointer in the kernel ABI** — SASS shows the parameter is a pointer,
  not a copy in the param space; the kernel dereferences a host-stack
  address.
- **Fix or lesson:** pass a **by-value struct** that fits the ≤4 KB param
  space (`ggml_cuda_ar3_chunk_params`, 144 B). Never pass raw C arrays by
  value to device kernels.

## 5. Heartbeat watchdog false-fires (v0.9 → v0.9.3)
- **Symptom:** false `_exit(70)`: startup **idle** at ~18.968 s / ~22.059 s
  (v0.9.1); **first request** at ~29 ms (v0.9.2) — heartbeat 89 s stale
  during eager warmup (§8.51–§8.53).
- **Root cause:** the heartbeat baseline was armed before the relevant phase:
  (a) before the capture decision (startup idle looked like a stall),
  (b) before the first generation became active (eager warmup > budget).
- **Fix or lesson:** four fixes in sequence — **Fix A**: arm the heartbeat
  only after the capture decision (gate `mode!=1`); **Fix C**: log before
  terminate + `fflush`; **v0.9.2**: `GGML_CUDA_AR_ACTIVE` server env bridge
  (server `process()` sets it on the active generation); **v0.9.3**: baseline
  `s_active_start_ms = max(hb, active_start)` → false-fires eliminated. The
  T27d-4a 8h05m exit 70 is a **real** stall, not an artifact (§8.54).

## 6. Silent death: a hang with no signal at all
- **Symptom:** T27d-3: progressive slowdown → hang; **no** watchdog fire
  (none existed yet), no E lines, no TDR (96 s), no CUDA error, no OOM — the
  process **silently died ~55 s after the hang** (§8.48/§8.49).
- **Root cause:** the crash window shows **PCIe 16.0→2.5 GT/s flapping**
  (Gen4→Gen1, a 6.4× bandwidth drop) — a degraded link (pitfall 7) under
  in-graph AR. Nothing in the normal error paths observes this.
- **Fix or lesson:** this is why the global **heartbeat watchdog** + stage
  detection + PCIe link monitor exist (v0.9, §8.50). Treat any hang that
  produces no CUDA error and no OOM as "link or graph-alignment failure"
  until proven otherwise.

## 7. Riser / extension cable signal integrity at Gen4
- **Symptom:** chronic PCIe link errors localized to phys-GPU1 (riser):
  `NAKrecv = 65535` (16-bit counter **saturated**, 100% of samples, saturated
  at **row 0** = load-independent), Replay ~123/s (~4M cumulative), Recovery
  ~2560/s (~83M cumulative) (§8.56–§8.60).
- **Root cause:** PCIe Gen4 (16 GT/s) is extremely signal-integrity-sensitive.
  A riser = longer trace + 2 extra connectors (impedance discontinuities) +
  EMI/crosstalk; most risers are **Gen3-designed** → chronic NAK/replay/
  recovery, a classic signal-integrity failure. Confirmed hardware:
  reproduced in **14/14 runs including a pure-stock build** (no custom AR);
  hub swap showed the same crash class (§8.58).
- **Fix or lesson:** replace with a quality Gen4 riser or go direct (done
  2026-11-11: NAKrecv 65535→0, Recovery ↓170,000×, §8.65). Diagnostic rule:
  **row-0 saturation = load-independent = physical layer** — check
  NAKrecv/Replay/Recovery before blaming code.

## 8. host-eager vs in-graph under a bad PCIe link
- **Symptom:** in-graph AR + the degraded riser (NAKrecv 65535) →
  position/graph alignment **race** → crash (exit 70), GPU1/2 spin to sm 100
  (T27d series); the 3-GPU butterfly also showed a Recovery storm (~73/s) vs
  2-GPU near-zero (§8.47–§8.49, §8.58).
- **Root cause:** a baked CUDA graph fixes AR positions/layout at capture
  time; NAK-driven retransmits shift link timing and race the baked
  positions. Host-eager has no baked graph — positions are computed per call
  — so NAKs are just retransmits (link stays up) and the host-side timeout
  is recoverable.
- **Fix or lesson:** this is **why production is host-eager**
  (`INGRAPH=0`). In-graph AR remains available as a *stability variant*
  (≈ host-eager MTP-off speed, not faster — the AR is a sync wait, not
  host-dispatch-bound), but was never run with MTP on this rig.

## Monitoring checklist
- **PCIe per GPU:** `NAKrecv / Replay / Recovery` — **row 0 =
  load-independent**; row-0 saturation (e.g., NAKrecv 65535) = physical-layer
  fault, not workload.
- **Host watchdog:** `GGML_CUDA_AR_SPIN_BUDGET_MS` (default 500 ms, soak
  20000 ms) — any fire is significant; check `ar_watchdog_crash.txt`
  (v0.9.4+).
- **Heartbeat watchdog:** `GGML_CUDA_AR_HEARTBEAT_BUDGET_MS` (default 5000
  ms, soak 20000 ms).
- **Per-GPU VRAM:** steady ~10.2–12.6 GB/card, peak ~13.3–14.6 GB < 16 GB on
  the reference rig; watch for unbounded growth (none observed).
- **MTP acceptance:** expect ~0.68–0.78; a drop signals a decode-path change
  (quant, wire format, split).
