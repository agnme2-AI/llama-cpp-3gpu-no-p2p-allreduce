#include "allreduce.cuh"

#if !defined(GGML_USE_MUSA)

#include "convert.cuh"
#include "ggml-impl.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
// kernel32 declarations (instead of <processthreadsapi.h> -- the CUDA cudafe
// preprocessor pass cannot parse Windows SDK headers: winnt.h "No Target
// Architecture").  kernel32 is already in the import table.
extern "C" {
void *   GetCurrentProcess(void);
int      TerminateProcess(void * hProcess, unsigned int uExitCode);
}
#endif

// ---------------------------------------------------------------------------
// AllReduce for tensor-parallel inference across two or three GPUs (CUDA or
// ROCm/HIP).
//
// Provides an in-place sum reduction over matching tensors on two or three
// GPUs in the same process.  Used by the tensor-split path alongside NCCL;
// targets setups without NVLink/xGMI, where data is exchanged between the
// GPUs by staging it through pinned host memory over PCIe.
//
// n_devices == 2: the two-GPU sniper pipeline (BF16 wire, chunked kernel +
// copy-engine paths below).
// n_devices == 3: the S4 Phase 1 hub-and-spoke pipeline -- a single 2-round
// chunked kernel with an F32 wire for ALL sizes (decode and prefill),
// bit-exact with the stock 3-GPU butterfly accumulation order:
//   R0 (hub)   = (R0 + R2) + R1
//   R1 (spoke) = R1 + (R0 + R2)
//   R2 (spoke) = R0_final (raw copy)
// (The prefill BF16-wire fast path is S4 Phase 2, added after the Phase 1
// hang-test acceptance.)
//
// Two reduction strategies are selected per call by tensor size:
//
//   * Chunked kernel path (small reductions): a single CUDA kernel both
//     stages data through pinned host memory and performs the local sum.
//     Cross-GPU synchronization happens *inside the kernel* (busy-wait on
//     a host-memory flag), which keeps launch overhead low for the
//     latency-sensitive token-generation case.
//
//   * Copy-engine path (large reductions): the transfer is split into
//     D2H + H2D cudaMemcpyAsync chunks driven by the GPU's copy engine,
//     followed by a small device-side add kernel.  Cross-GPU
//     synchronization happens *outside the kernel*, via CUDA events
//     between streams.  This keeps the compute engine free while large
//     transfers are in flight, which matters for prefill-sized tensors.
//     Reductions larger than the per-call inner cap are processed by an
//     outer chunker that issues sequential inner calls.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Sniper configuration: Qwen3.8-27B (bartowski Q6_K_L) only.
// Single model, F32 input tensors with a BF16 on-wire (the exact arithmetic of
// the upstream b11887 default for this model -- its bf16_threshold=1 sent
// every F32 AllReduce over a BF16 wire), hardcoded slab geometry, and a WDDM
// TDR watchdog budget.  KV cache is q8_0-only (see fattn.cu).  See
// temp/3gpu_5060ti_custom_ar_impl_plan_2026-10-27.md (S1-S3).
// ---------------------------------------------------------------------------
#define GGML_AR_QWEN_HIDDEN        5120   // Qwen3.8-27B hidden size
#define GGML_AR_QWEN_MAX_TOK       8      // decode: 1 target + 4 MTP draft + margin
#define GGML_AR_QWEN_UBATCH_MAX    2048   // prefill cap; ARs above this are rejected
#define GGML_AR_ELEM_BYTES         4      // input tensor type: F32 (residual stream)
#define GGML_AR_WIRE_BYTES         2      // on-wire type: BF16 (halves the PCIe bytes)
#define GGML_AR_DECODE_WIRE_MAX    ((size_t) GGML_AR_QWEN_MAX_TOK * GGML_AR_QWEN_HIDDEN * GGML_AR_WIRE_BYTES)     // 80 KB
#define GGML_AR_PREFILL_WIRE_MAX   ((size_t) GGML_AR_QWEN_UBATCH_MAX * GGML_AR_QWEN_HIDDEN * GGML_AR_WIRE_BYTES)  // 20 MB
#define GGML_AR_BLOCKS             8      // chunked kernel grid.x (PCIe store parallelism)
#define GGML_AR_THREADS            256    // chunked kernel block.x
#define GGML_AR_SPIN_BUDGET_MS     500    // TDR watchdog budget (0 = legacy infinite spin)
#define GGML_AR_SPIN_NS            100    // __nanosleep interval (PCIe bus pressure knob)
#define GGML_AR_COPY_THRESHOLD     (1024 * 1024)   // wire bytes; >= this takes the copy-engine path
#define GGML_AR_COPY_CHUNK         (1024 * 1024)   // fixed copy-engine D2H/H2D chunk
#define GGML_AR3_BUF_BYTES         (4 * 1024 * 1024) // S4 P1: 3-rank F32 staging slab
                                                      // (4 MB x 4 buffers x POOL_SIZE slots)
// S4 P1.5b: max chunks per 3-rank AR (10.5M elems / 1M slab = 10; margin 12).
// The fused launch grid is BLOCKS x n_chunks; the kernel params carry the
// per-chunk slot/token/offset arrays (fixed size).
static constexpr int GGML_AR3_MAX_CHUNKS = 12;

// S4 Phase 2 (opt-in, GGML_CUDA_AR_BF16_PREFILL): N=3 prefill-sized ARs whose
// F32 input nbytes >= this route to a BF16-wire hub-and-spoke variant that
// halves the PCIe bytes.  Decode ARs (small ne, latency-bound) stay on the F32
// path.  1 MB cleanly sits between decode (~40 KB) and a 512-tok prefill
// (~10.5 MB).
static constexpr size_t GGML_AR3_BF16_PREFILL_MIN_BYTES = (size_t) 1 << 20;

// Round 7 (c): in-graph AllReduce -- decode-sized ARs baked into the
// captured CUDA graphs (one kernel per rank per AR position), so the host
// no longer dispatches them (the ~195 us/AR host-eager cost goes away).
// Decode-only: ne <= 8 tokens x hidden = 40960 elements.  Each AR position
// gets DEDICATED staging (4 buffers x 160 KB mapped pinned, allocated
// lazily at registration) plus its own arrival ring and generation
// counters; prefill ARs stay on the pool path.  Opt-in via
// GGML_CUDA_AR_INGRAPH=1 (default 0 = unchanged host-eager dispatch).
static constexpr int64_t  GGML_AR3_INGRAPH_MAX_NE =
    (int64_t) GGML_AR_QWEN_MAX_TOK * GGML_AR_QWEN_HIDDEN;                // 40960
static constexpr size_t   GGML_AR3_INGRAPH_BUF_BYTES =
    (size_t) GGML_AR_QWEN_MAX_TOK * GGML_AR_QWEN_HIDDEN * GGML_AR_ELEM_BYTES; // 160 KB
static constexpr int      GGML_CUDA_AR_INGRAPH_MAX_POS = 512;

// ---------------------------------------------------------------------------
// Cross-GPU signal mechanism
//
// One int per (slot, rank) pair in pinned host memory.  Each AR call writes a
// strictly increasing token (= the AR call number) into its own arrival int.
// The peer spins until its read of the other's arrival int equals the token
// it expects for this call -- a mismatch means the peer hasn't arrived yet.
// Tokens never repeat over realistic call rates (32-bit int wraps in tens of
// days at thousands of ARs/sec), so arrival ints don't need to be reset
// between calls; we initialize once at pipeline init and let the values
// accumulate.
//
// There is exactly one writer (the owning GPU) and one reader (the peer), so
// we don't need atomics.  A volatile store paired with __threadfence_system()
// provides the release ordering that makes the D2H writes visible system-wide
// before the arrival token is observed.
//
// atomicAdd_system() requires hostNativeAtomicSupported, which is unavailable
// on PCIe-attached consumer GPUs without NVLink, so the volatile path is the
// portable choice.
// ---------------------------------------------------------------------------

static __device__ __forceinline__ void ggml_cuda_ar_signal_set(int * p, int token) {
    *(volatile int *)p = token;
}
static __device__ __forceinline__ int ggml_cuda_ar_signal_get(const int * p) {
    return *(const volatile int *)p;
}

// Byte spacing between adjacent arrival ints.  64 bytes (one cache line)
// ensures each GPU/block's arrival slot lives on its own line, preventing
// false-sharing stalls on the polling GPU.
static constexpr size_t GGML_CUDA_AR_ARRIVAL_STRIDE = 64;

// Number of blocks the chunked kernel launches with.  Each block stripes a
// disjoint slice of the data and synchronizes through its own arrival-token
// slot so multiple SMs can pump PCIe stores in parallel.
static constexpr int GGML_CUDA_AR_KERNEL_BLOCKS = GGML_AR_BLOCKS;

// ---------------------------------------------------------------------------
// Chunked kernel AllReduce -- 2 GPUs, F32 in / BF16 wire (sniper:
// Qwen3.8-27B).  The non-templated form of the upstream <float, nv_bfloat16>
// instantiation -- the exact arithmetic the stock build ran for this model
// (its bf16_threshold=1 sent every F32 AllReduce over a BF16 wire).
//
// Both GPUs run this kernel simultaneously on independent streams.  sendbuf
// and recvbuf live in the caller's tensor (F32); host_mine / host_other carry
// BF16 data through mapped pinned host memory over PCIe.
//
// Each GPU runs three phases:
//
//   Phase 1 (all threads): cast sendbuf F32 -> BF16 and store as
//                          single-instruction-width vectors into host_mine.
//                          __threadfence_system() commits these writes to
//                          host memory.
//   Phase 2 (thread 0):    write token to arrival_mine; BOUNDED spin until
//                          arrival_other == token (WDDM TDR watchdog, below).
//   Phase 3 (all threads): read BF16 vectors from host_other and sum with the
//                          local sendbuf value, both sides rounded through
//                          BF16 first and accumulated in F32 (identical
//                          arithmetic to the upstream <float, nv_bfloat16>
//                          instantiation -- bit-equivalent across devices).
//
// Multi-block: blocks stripe vectors across (gridDim.x * blockDim.x) global
// threads to keep multiple SMs issuing PCIe stores in parallel.  Each block
// has its own arrival-token slot (offset by blockIdx.x * ARRIVAL_STRIDE);
// thread 0 of each block signals/spins on that slot independently of other
// blocks.  Tail elements (the leftover < ELEMS_PER_VEC at the end) are
// handled only by block 0 to avoid cross-block writes to the same slots.
//
// WDDM TDR watchdog (host-side, S2.2c): the phase-2 spin is UNBOUNDED -- a
// kernel-side hang word proved unreliable under WDDM (device->host writes to
// mapped pinned memory were not observed by the host watchdog thread, S3b
// finding: fake_hang=1 produced garbage rounds for seconds with no detection).
// The host watchdog thread instead polls the AR completion event and exits
// (default) if the kernel has not completed within the budget -- well under
// the 2s WDDM TDR default, so a dead peer can never trigger a driver reset.
// fake_hang skips the arrival signal (a real hang) purely to exercise the
// host watchdog end-to-end.
// ---------------------------------------------------------------------------
static __global__ void ggml_cuda_ar_kernel_f32bf16(
        const float *         __restrict__ sendbuf,
        float *               __restrict__ recvbuf,
        nv_bfloat16 *         __restrict__ host_mine,
        const nv_bfloat16 *   __restrict__ host_other,
        int                          count,
        int *                        arrival_mine,
        const int *                  arrival_other,
        int                          token,
        int                          spin_ns,
        int                          fake_hang) {

    // 16B vector unit (Volta+): 8 BF16 wire elements.  Each phase-1 iter
    // writes one vector to host memory; each phase-3 iter reads one and
    // produces ELEMS_PER_VEC sums.
    constexpr int ELEMS_PER_VEC = ggml_cuda_get_max_cpy_bytes() / sizeof(nv_bfloat16);
    constexpr int ARRIVAL_INTS  = (int)(GGML_CUDA_AR_ARRIVAL_STRIDE / sizeof(int));

    const int tid       = threadIdx.x;
    const int nt        = blockDim.x;
    const int bid       = blockIdx.x;
    const int gtid      = bid * nt + tid;
    const int gnt       = gridDim.x * nt;
    const int count_vec = count / ELEMS_PER_VEC;
    const int tail      = count_vec * ELEMS_PER_VEC;

    // Phase 1: cast sendbuf (F32) -> BF16 wire vectors, store into host_mine.
    {
        for (int i = gtid; i < count_vec; i += gnt) {
            const int off = i * ELEMS_PER_VEC;
            nv_bfloat16 wire[ELEMS_PER_VEC];
            #pragma unroll
            for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                wire[k] = ggml_cuda_cast<nv_bfloat16>(sendbuf[off + k]);
            }
            ggml_cuda_memcpy_1<sizeof(wire)>(&host_mine[off], wire);
        }
        if (bid == 0 && tid < count - tail) {
            host_mine[tail + tid] = ggml_cuda_cast<nv_bfloat16>(sendbuf[tail + tid]);
        }
    }

    // Commit this block's host writes before signalling.
    __threadfence_system();
    __syncthreads();

    // Phase 2: thread 0 of each block signals on its own arrival slot, then
    // spins (UNBOUNDED -- the host-side watchdog is the hang detector, see
    // file header) for the matching slot from the peer.  Per-block tokens
    // mean blocks proceed independently -- no inter-block barrier needed.
    if (tid == 0) {
        int       * my_slot    = arrival_mine  + bid * ARRIVAL_INTS;
        const int * other_slot = arrival_other + bid * ARRIVAL_INTS;

        if (!fake_hang) {
            // Test hook (GGML_CUDA_AR_FAKE_HANG): skip the signal so the
            // peer (and we) really hang -- exercises the host watchdog.
            ggml_cuda_ar_signal_set(my_slot, token);
            __threadfence_system(); // make our signal visible system-wide
        }

        while (ggml_cuda_ar_signal_get(other_slot) != token) {
#ifdef GGML_USE_HIP
            // Equals ~100ns at 2500 MHz (sleeps for n * [1,64] clock cycles)
            __builtin_amdgcn_s_sleep(4);
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
            __nanosleep(spin_ns);
#else
            NO_DEVICE_CODE;
#endif
        }
    }

    __syncthreads();

    // Acquire peer's host_other writes (this block's stripe of them).
    __threadfence_system();

    // Phase 3: read peer's BF16 wire vector; round both sides through BF16
    // and accumulate in F32 (upstream bit-equivalent arithmetic), write
    // recvbuf.
    {
        for (int i = gtid; i < count_vec; i += gnt) {
            const int off = i * ELEMS_PER_VEC;
            nv_bfloat16 wire[ELEMS_PER_VEC];
            ggml_cuda_memcpy_1<sizeof(wire)>(wire, &host_other[off]);
            #pragma unroll
            for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                const nv_bfloat16 d_low = ggml_cuda_cast<nv_bfloat16>(sendbuf[off + k]);
                recvbuf[off + k] = ggml_cuda_cast<float>(
                    ggml_cuda_cast<float>(d_low) + ggml_cuda_cast<float>(wire[k]));
            }
        }
        if (bid == 0 && tid < count - tail) {
            const nv_bfloat16 d_low = ggml_cuda_cast<nv_bfloat16>(sendbuf[tail + tid]);
            recvbuf[tail + tid] = ggml_cuda_cast<float>(
                ggml_cuda_cast<float>(d_low) +
                ggml_cuda_cast<float>(host_other[tail + tid]));
        }
    }
}

// Combined load-add kernel (F32 dst, BF16 src, sniper).  The peer's
// contribution arrives as BF16 wire; both sides are rounded through BF16 and
// accumulated in F32 -- identical arithmetic to the upstream
// <float, nv_bfloat16> instantiation (bit-equivalent).
static __global__ void ggml_cuda_ar_add_kernel_f32bf16(
        float * __restrict__ dst,
        const nv_bfloat16 * __restrict__ src,
        int count) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int nt  = gridDim.x * blockDim.x;
    for (int i = tid; i < count; i += nt) {
        const nv_bfloat16 d_low = ggml_cuda_cast<nv_bfloat16>(dst[i]);
        dst[i] = ggml_cuda_cast<float>(
            ggml_cuda_cast<float>(d_low) + ggml_cuda_cast<float>(src[i]));
    }
}

// ---------------------------------------------------------------------------
// Chunked kernel AllReduce -- 3 GPUs, F32 in / F32 wire / F32 out (sniper,
// S4 Phase 1, fused chunked launch since Phase 1.5b).
//
// ONE launch per rank per AR (Phase 1.5b): the grid covers all chunks of
// the AR (blockId = c * GGML_CUDA_AR_KERNEL_BLOCKS + block-in-chunk).
// Each (chunk, block) pair owns a disjoint element stripe, its own staging
// slot (host_off[c] / arr_off[c], slot c) and its own token (tokens[c]).
// Chunks of the same AR run concurrently -- they touch disjoint slots and
// carry unique tokens, so the per-(chunk,block) protocol is unchanged and
// the in-kernel spins stay deadlock-free.  This removes the per-chunk WDDM
// launch/context submissions (Phase 0: ~200us/AR host residual) and adds
// intra-AR PCIe parallelism.  Rank `role` selects the code path
// (0 = hub R0, 1 = spoke R1, 2 = spoke R2).
//
// Two rounds, per (chunk, block) independent (each block owns a disjoint
// element stripe plus its own per-group arrival slots):
//
//   Round A: R1/R2 copy their own F32 stripe to pinned host1/host2 (D2H)
//            and signal arrival1/arrival2.  R0 spins (thread 0 per block)
//            on both tokens, then reads host1/host2 stripes over PCIe,
//            computes acc0 = R0 + R2 and final = acc0 + R1 (the stock
//            3-GPU butterfly accumulation order -- raw F32 adds, no
//            rounding), writes acc0/final to pinned hostA/hostF, and
//            signals arrivalA/arrivalF.
//   Round B: R1 spins on arrivalA and does R1 = R1 + hostA; R2 spins on
//            arrivalF and does R2 = hostF (raw copy).
//
// The wire is raw F32, so the arithmetic is bit-identical to the stock
// 3-GPU butterfly (which also moves raw F32 over PCIe via the meta
// backend's staged copies).  The cost vs. the Phase 2 BF16 prefill path is
// 2x the PCIe bytes on prefill-sized ARs; decode ARs are latency-bound and
// gain nothing from the compression either.
//
// Arrival groups (one int per (slot, block)):
//   group 0 = R1 round-A signal, group 1 = R2 round-A signal,
//   group 2 = hub acc0 ready,      group 3 = hub final ready.
//
// WDDM TDR watchdog: same contract as the 2-GPU kernel -- the spins are
// unbounded, the host watchdog thread watches a per-rank completion event
// and self-terminates past the budget.  fake_hang makes a spoke skip its
// round-A signal so the hub (and the spoke itself, in round B) really hang.
// ---------------------------------------------------------------------------

// Per-chunk slot/token/offset table for the fused launch, passed to the
// kernel BY VALUE.  A fixed-size array in a __global__ parameter list is
// adjusted to a pointer by C++ (array-to-pointer decay, [dcl.fct]p9 -- no
// by-value array kernel ABI exists), so passing the host's local arrays
// directly hands the kernel a host stack address that faults on the first
// in-kernel dereference (illegal memory access -- the Phase 1.5 A-group
// crash).  A struct parameter is copied by value into the kernel parameter
// space (3 x 12 x 4 B = 144 B << 4 KB param limit).
struct ggml_cuda_ar3_chunk_params {
    int host_off[GGML_AR3_MAX_CHUNKS]; // F32 staging elems, relative to slot 0
    int arr_off[GGML_AR3_MAX_CHUNKS];  // arrival-ring ints,  relative to slot 0
    int tokens[GGML_AR3_MAX_CHUNKS];   // per-chunk arrival tokens
};

static __global__ void ggml_cuda_ar_kernel_3r_f32(
        const float *         __restrict__ sendbuf,
        float *               __restrict__ recvbuf,
        float *               __restrict__ host_self,
        const float *         __restrict__ host_peer1,
        const float *         __restrict__ host_peer2,
        float *               __restrict__ host_out_a,
        float *               __restrict__ host_out_f,
        const float *         __restrict__ host_in_a,
        const float *         __restrict__ host_in_f,
        int                   ne,
        int                   chunk_elems,
        int                   n_chunks,
        int                   role,
        int *                 arr_base,
        ggml_cuda_ar3_chunk_params cp,
        int                   spin_ns,
        int                   fake_hang) {

    // 16B vector unit (Volta+): 4 F32 wire elements.
    constexpr int ELEMS_PER_VEC = ggml_cuda_get_max_cpy_bytes() / sizeof(float);
    constexpr int ARRIVAL_INTS  = (int)(GGML_CUDA_AR_ARRIVAL_STRIDE / sizeof(int));
    constexpr int GROUP_INTS    = GGML_CUDA_AR_KERNEL_BLOCKS * ARRIVAL_INTS;

    // Grid covers all chunks: blockId = c * BLOCKS + bid.
    const int bid = blockIdx.x % GGML_CUDA_AR_KERNEL_BLOCKS;
    const int c   = blockIdx.x / GGML_CUDA_AR_KERNEL_BLOCKS;
    if (c >= n_chunks) {
        return;
    }

    const int count = (chunk_elems < ne - c * chunk_elems) ?
                      chunk_elems : (ne - c * chunk_elems);
    const int eoff  = c * chunk_elems;
    const int token = cp.tokens[c];

    const float * sendbuf_c   = sendbuf    + eoff;
    float *       recvbuf_c   = recvbuf    + eoff;
    float *       host_self_c = host_self  + cp.host_off[c];
    const float * host_p1_c   = host_peer1 + cp.host_off[c];
    const float * host_p2_c   = host_peer2 + cp.host_off[c];
    float *       host_a_c    = host_out_a + cp.host_off[c];
    float *       host_f_c    = host_out_f + cp.host_off[c];
    const float * host_a_in_c = host_in_a  + cp.host_off[c];
    const float * host_f_in_c = host_in_f  + cp.host_off[c];

    int * arr1 = arr_base + cp.arr_off[c] + 0 * GROUP_INTS;
    int * arr2 = arr_base + cp.arr_off[c] + 1 * GROUP_INTS;
    int * arrA = arr_base + cp.arr_off[c] + 2 * GROUP_INTS;
    int * arrF = arr_base + cp.arr_off[c] + 3 * GROUP_INTS;

    const int tid       = threadIdx.x;
    const int nt        = blockDim.x;
    const int gtid      = bid * nt + tid;
    const int gnt       = GGML_CUDA_AR_KERNEL_BLOCKS * nt;
    const int count_vec = count / ELEMS_PER_VEC;
    const int tail      = count_vec * ELEMS_PER_VEC;

    if (role != 0) {
        // ---------------- spoke (R1 / R2) ----------------
        // Round A: D2H the own F32 stripe to pinned host_self (raw F32).
        {
            float wire[ELEMS_PER_VEC];
            for (int i = gtid; i < count_vec; i += gnt) {
                const int off = i * ELEMS_PER_VEC;
                #pragma unroll
                for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                    wire[k] = sendbuf_c[off + k];
                }
                ggml_cuda_memcpy_1<sizeof(wire)>(&host_self_c[off], wire);
            }
            if (bid == 0 && tid < count - tail) {
                host_self_c[tail + tid] = sendbuf_c[tail + tid];
            }
        }

        __threadfence_system();
        __syncthreads();

        // Signal round A, then spin for the hub's round-B token.
        if (tid == 0) {
            int *       self_slot = (role == 1 ? arr1 : arr2) + bid * ARRIVAL_INTS;
            const int * wait_slot = (role == 1 ? arrA : arrF) + bid * ARRIVAL_INTS;

            if (!fake_hang) {
                ggml_cuda_ar_signal_set(self_slot, token);
                __threadfence_system(); // make our signal visible system-wide
            }

            while (ggml_cuda_ar_signal_get(wait_slot) != token) {
#ifdef GGML_USE_HIP
                __builtin_amdgcn_s_sleep(4);
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
                __nanosleep(spin_ns);
#else
                NO_DEVICE_CODE;
#endif
            }
        }

        __syncthreads();

        // Acquire the hub's hostA/hostF writes (this block's stripe).
        __threadfence_system();

        // Round B: R1 = R1 + hostA (acc0); R2 = hostF (raw copy).
        if (role == 1) {
            float wire[ELEMS_PER_VEC];
            for (int i = gtid; i < count_vec; i += gnt) {
                const int off = i * ELEMS_PER_VEC;
                ggml_cuda_memcpy_1<sizeof(wire)>(wire, &host_a_in_c[off]);
                #pragma unroll
                for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                    recvbuf_c[off + k] = sendbuf_c[off + k] + wire[k];
                }
            }
            if (bid == 0 && tid < count - tail) {
                recvbuf_c[tail + tid] = sendbuf_c[tail + tid] + host_a_in_c[tail + tid];
            }
        } else {
            float wire[ELEMS_PER_VEC];
            for (int i = gtid; i < count_vec; i += gnt) {
                const int off = i * ELEMS_PER_VEC;
                ggml_cuda_memcpy_1<sizeof(wire)>(wire, &host_f_in_c[off]);
                ggml_cuda_memcpy_1<sizeof(wire)>(&recvbuf_c[off], wire);
            }
            if (bid == 0 && tid < count - tail) {
                recvbuf_c[tail + tid] = host_f_in_c[tail + tid];
            }
        }
    } else {
        // ---------------- hub (R0) ----------------
        // Spin for both spokes' round-A tokens (per-block slots).
        if (tid == 0) {
            const int * s1 = arr1 + bid * ARRIVAL_INTS;
            const int * s2 = arr2 + bid * ARRIVAL_INTS;
            while (ggml_cuda_ar_signal_get(s1) != token ||
                   ggml_cuda_ar_signal_get(s2) != token) {
#ifdef GGML_USE_HIP
                __builtin_amdgcn_s_sleep(4);
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
                __nanosleep(spin_ns);
#else
                NO_DEVICE_CODE;
#endif
            }
        }

        __syncthreads();

        // Acquire both spokes' host1/host2 writes (this block's stripe).
        __threadfence_system();

        // Read both spokes' stripes over PCIe, compute acc0 = R0 + R2 and
        // final = acc0 + R1 (stock butterfly accumulation order), D2H both
        // to pinned hostA/hostF, write final in place.
        {
            float v1[ELEMS_PER_VEC], v2[ELEMS_PER_VEC];
            for (int i = gtid; i < count_vec; i += gnt) {
                const int off = i * ELEMS_PER_VEC;
                #pragma unroll
                for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                    v1[k] = host_p1_c[off + k];
                    v2[k] = host_p2_c[off + k];
                }
                float acc[ELEMS_PER_VEC], fin[ELEMS_PER_VEC];
                #pragma unroll
                for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                    acc[k] = sendbuf_c[off + k] + v2[k];
                    fin[k] = acc[k] + v1[k];
                }
                ggml_cuda_memcpy_1<sizeof(acc)>(&host_a_c[off], acc);
                ggml_cuda_memcpy_1<sizeof(fin)>(&host_f_c[off], fin);
                #pragma unroll
                for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                    recvbuf_c[off + k] = fin[k];
                }
            }
            if (bid == 0 && tid < count - tail) {
                const int off = tail + tid;
                const float acc = sendbuf_c[off] + host_p2_c[off];
                const float fin = acc + host_p1_c[off];
                host_a_c[off] = acc;
                host_f_c[off] = fin;
                recvbuf_c[off] = fin;
            }
        }

        __threadfence_system();
        __syncthreads();

        // Signal round B: this block's acc0 / final stripes are system-visible.
        if (tid == 0) {
            ggml_cuda_ar_signal_set(arrA + bid * ARRIVAL_INTS, token);
            __threadfence_system();
            ggml_cuda_ar_signal_set(arrF + bid * ARRIVAL_INTS, token);
            __threadfence_system();
        }
    }
}

// ---------------------------------------------------------------------------
// S4 Phase 2 (opt-in): N=3 BF16-wire hub-and-spoke AllReduce kernel.
//
// Identical control flow to ggml_cuda_ar_kernel_3r_f32 (spoke D2H -> pinned,
// hub reads + F32-accumulates + D2H -> pinned, spoke reads + adds/copies), but
// the wire between hub and spokes is BF16 (GGML_AR_WIRE_BYTES) instead of F32,
// halving the PCIe bytes.  The accumulation stays in F32: the hub reads the
// BF16 spokes, adds in F32, writes the F32 result in place; the spokes read
// the hub's BF16 stripes and add (R1) / copy (R2) in F32.  Precision is
// "BF16 wire, F32 accumulation" -- the same class as the 2-GPU sniper's
// to_bf16_cuda_t path (already validated).
//
// Only prefill-sized ARs (F32 nbytes >= GGML_AR3_BF16_PREFILL_MIN_BYTES) are
// routed here; decode stays on the F32 kernel.
static __global__ void ggml_cuda_ar_kernel_3r_f32bf16(
        const float *           __restrict__ sendbuf,
        float *                 __restrict__ recvbuf,
        nv_bfloat16 *           __restrict__ host_self,
        const nv_bfloat16 *     __restrict__ host_peer1,
        const nv_bfloat16 *     __restrict__ host_peer2,
        nv_bfloat16 *           __restrict__ host_out_a,
        nv_bfloat16 *           __restrict__ host_out_f,
        const nv_bfloat16 *     __restrict__ host_in_a,
        const nv_bfloat16 *     __restrict__ host_in_f,
        int                     ne,
        int                     chunk_elems,
        int                     n_chunks,
        int                     role,
        int *                   arr_base,
        ggml_cuda_ar3_chunk_params cp,
        int                     spin_ns,
        int                     fake_hang) {

    // 16B vector unit (Volta+): 8 BF16 wire elements per 16B (vs 4 F32).
    constexpr int ELEMS_PER_VEC = ggml_cuda_get_max_cpy_bytes() / sizeof(nv_bfloat16);
    constexpr int ARRIVAL_INTS  = (int)(GGML_CUDA_AR_ARRIVAL_STRIDE / sizeof(int));
    constexpr int GROUP_INTS    = GGML_CUDA_AR_KERNEL_BLOCKS * ARRIVAL_INTS;

    const int bid = blockIdx.x % GGML_CUDA_AR_KERNEL_BLOCKS;
    const int c   = blockIdx.x / GGML_CUDA_AR_KERNEL_BLOCKS;
    if (c >= n_chunks) {
        return;
    }

    const int count = (chunk_elems < ne - c * chunk_elems) ?
                      chunk_elems : (ne - c * chunk_elems);
    const int eoff  = c * chunk_elems;
    const int token = cp.tokens[c];

    const float *           sendbuf_c   = sendbuf    + eoff;
    float *                 recvbuf_c   = recvbuf    + eoff;
    nv_bfloat16 *           host_self_c = host_self  + cp.host_off[c];
    const nv_bfloat16 *     host_p1_c   = host_peer1 + cp.host_off[c];
    const nv_bfloat16 *     host_p2_c   = host_peer2 + cp.host_off[c];
    nv_bfloat16 *           host_a_c    = host_out_a + cp.host_off[c];
    nv_bfloat16 *           host_f_c    = host_out_f + cp.host_off[c];
    const nv_bfloat16 *     host_a_in_c = host_in_a  + cp.host_off[c];
    const nv_bfloat16 *     host_f_in_c = host_in_f  + cp.host_off[c];

    int * arr1 = arr_base + cp.arr_off[c] + 0 * GROUP_INTS;
    int * arr2 = arr_base + cp.arr_off[c] + 1 * GROUP_INTS;
    int * arrA = arr_base + cp.arr_off[c] + 2 * GROUP_INTS;
    int * arrF = arr_base + cp.arr_off[c] + 3 * GROUP_INTS;

    const int tid       = threadIdx.x;
    const int nt        = blockDim.x;
    const int gtid      = bid * nt + tid;
    const int gnt       = GGML_CUDA_AR_KERNEL_BLOCKS * nt;
    const int count_vec = count / ELEMS_PER_VEC;
    const int tail      = count_vec * ELEMS_PER_VEC;

    if (role != 0) {
        // ---------------- spoke (R1 / R2) ----------------
        // Round A: D2H the own F32 stripe, cast to BF16 into pinned host_self.
        {
            nv_bfloat16 wire[ELEMS_PER_VEC];
            for (int i = gtid; i < count_vec; i += gnt) {
                const int off = i * ELEMS_PER_VEC;
                #pragma unroll
                for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                    wire[k] = ggml_cuda_cast<nv_bfloat16>(sendbuf_c[off + k]);
                }
                ggml_cuda_memcpy_1<sizeof(wire)>(&host_self_c[off], wire);
            }
            if (bid == 0 && tid < count - tail) {
                host_self_c[tail + tid] = ggml_cuda_cast<nv_bfloat16>(sendbuf_c[tail + tid]);
            }
        }

        __threadfence_system();
        __syncthreads();

        // Signal round A, then spin for the hub's round-B token.
        if (tid == 0) {
            int *       self_slot = (role == 1 ? arr1 : arr2) + bid * ARRIVAL_INTS;
            const int * wait_slot = (role == 1 ? arrA : arrF) + bid * ARRIVAL_INTS;

            if (!fake_hang) {
                ggml_cuda_ar_signal_set(self_slot, token);
                __threadfence_system(); // make our signal visible system-wide
            }

            while (ggml_cuda_ar_signal_get(wait_slot) != token) {
#ifdef GGML_USE_HIP
                __builtin_amdgcn_s_sleep(4);
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
                __nanosleep(spin_ns);
#else
                NO_DEVICE_CODE;
#endif
            }
        }

        __syncthreads();

        // Acquire the hub's hostA/hostF writes (this block's stripe).
        __threadfence_system();

        // Round B: R1 = R1 + hostA (acc0, BF16->F32); R2 = hostF (raw copy).
        if (role == 1) {
            nv_bfloat16 wire[ELEMS_PER_VEC];
            for (int i = gtid; i < count_vec; i += gnt) {
                const int off = i * ELEMS_PER_VEC;
                ggml_cuda_memcpy_1<sizeof(wire)>(wire, &host_a_in_c[off]);
                #pragma unroll
                for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                    recvbuf_c[off + k] = sendbuf_c[off + k] + ggml_cuda_cast<float>(wire[k]);
                }
            }
            if (bid == 0 && tid < count - tail) {
                recvbuf_c[tail + tid] = sendbuf_c[tail + tid] +
                    ggml_cuda_cast<float>(host_a_in_c[tail + tid]);
            }
        } else {
            nv_bfloat16 wire[ELEMS_PER_VEC];
            for (int i = gtid; i < count_vec; i += gnt) {
                const int off = i * ELEMS_PER_VEC;
                ggml_cuda_memcpy_1<sizeof(wire)>(wire, &host_f_in_c[off]);
                #pragma unroll
                for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                    recvbuf_c[off + k] = ggml_cuda_cast<float>(wire[k]);
                }
            }
            if (bid == 0 && tid < count - tail) {
                recvbuf_c[tail + tid] = ggml_cuda_cast<float>(host_f_in_c[tail + tid]);
            }
        }
    } else {
        // ---------------- hub (R0) ----------------
        // Spin for both spokes' round-A tokens (per-block slots).
        if (tid == 0) {
            const int * s1 = arr1 + bid * ARRIVAL_INTS;
            const int * s2 = arr2 + bid * ARRIVAL_INTS;
            while (ggml_cuda_ar_signal_get(s1) != token ||
                   ggml_cuda_ar_signal_get(s2) != token) {
#ifdef GGML_USE_HIP
                __builtin_amdgcn_s_sleep(4);
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
                __nanosleep(spin_ns);
#else
                NO_DEVICE_CODE;
#endif
            }
        }

        __syncthreads();

        // Acquire both spokes' host1/host2 writes (this block's stripe).
        __threadfence_system();

        // Read both spokes' BF16 stripes over PCIe, compute acc0 = R0 + R2
        // and final = acc0 + R1 (stock butterfly order, F32 accumulation),
        // D2H both to pinned hostA/hostF as BF16, write final in place.
        {
            nv_bfloat16 b1[ELEMS_PER_VEC], b2[ELEMS_PER_VEC];
            for (int i = gtid; i < count_vec; i += gnt) {
                const int off = i * ELEMS_PER_VEC;
                #pragma unroll
                for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                    b1[k] = host_p1_c[off + k];
                    b2[k] = host_p2_c[off + k];
                }
                float       acc[ELEMS_PER_VEC], fin[ELEMS_PER_VEC];
                nv_bfloat16 acc_bf[ELEMS_PER_VEC], fin_bf[ELEMS_PER_VEC];
                #pragma unroll
                for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                    acc[k]    = sendbuf_c[off + k] + ggml_cuda_cast<float>(b2[k]);
                    fin[k]    = acc[k] + ggml_cuda_cast<float>(b1[k]);
                    acc_bf[k] = ggml_cuda_cast<nv_bfloat16>(acc[k]);
                    fin_bf[k] = ggml_cuda_cast<nv_bfloat16>(fin[k]);
                }
                ggml_cuda_memcpy_1<sizeof(acc_bf)>(&host_a_c[off], acc_bf);
                ggml_cuda_memcpy_1<sizeof(fin_bf)>(&host_f_c[off], fin_bf);
                #pragma unroll
                for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                    recvbuf_c[off + k] = fin[k];
                }
            }
            if (bid == 0 && tid < count - tail) {
                const int off = tail + tid;
                const float acc = sendbuf_c[off] + ggml_cuda_cast<float>(host_p2_c[off]);
                const float fin = acc + ggml_cuda_cast<float>(host_p1_c[off]);
                host_a_c[off] = ggml_cuda_cast<nv_bfloat16>(acc);
                host_f_c[off] = ggml_cuda_cast<nv_bfloat16>(fin);
                recvbuf_c[off] = fin;
            }
        }

        __threadfence_system();
        __syncthreads();

        // Signal round B: this block's acc0 / final stripes are system-visible.
        if (tid == 0) {
            ggml_cuda_ar_signal_set(arrA + bid * ARRIVAL_INTS, token);
            __threadfence_system();
            ggml_cuda_ar_signal_set(arrF + bid * ARRIVAL_INTS, token);
            __threadfence_system();
        }
    }
}

// ---------------------------------------------------------------------------
// Round 7 (c): in-graph 3-rank AllReduce kernel (decode-sized only).
//
// Same 2-round hub-and-spoke protocol as ggml_cuda_ar_kernel_3r_f32, with
// two differences that make it safe to bake into a captured CUDA graph:
//
//   1. RUNTIME TOKEN.  The arrival token is not a launch parameter (a baked
//      parameter would stale-match on the 2nd+ replay: the arrival words
//      would still hold the capture pass's token).  Instead each block's
//      thread 0 advances its generation
//          N = ++gen_ctr[role*8 + bid]
//      on the mapped-pinned counter for this (position, role, block).  Each
//      counter word is touched only by that rank's own block b, starts at
//      0, and is incremented exactly once per execution of this position on
//      that rank, so all 8 blocks of a (position, rank) -- and, by
//      lockstep, all three ranks -- agree on N for the execution.  The
//      arrival words hold N-1 (or 0) until this generation's producer
//      overwrites them with N, so the exact-match spin can never
//      stale-match, on the capture pass or on any replay.  No PCIe atomics:
//      atomicAdd_system needs hostNativeAtomicSupported, unavailable on
//      these GPUs; the single-writer RMW is race-free.
//
//   2. DEDICATED STAGING.  The four staging buffers and the 4-group
//      arrival ring are dedicated to this AR position (fixed pointers for
//      the life of the process) instead of pool slots, so the captured
//      kernel's parameters are valid on every replay.  Cross-generation
//      overwrite safety needs no extra fence: the protocol's per-block
//      handshakes order every consumer's read of a buffer before the
//      producer's next-generation write (the hub reads host1/host2 before
//      signalling arrA/arrF; the spokes -- whose next D2H to host1/host2
//      can only start after their previous kernel finished, i.e. after
//      they observed arrA/arrF -- and the hub overwrites hostA/hostF only
//      after seeing the next generation's arr1/arr2, which the spokes
//      write only in their next kernel), plus stream order (a rank's next
//      AR kernel starts only after its previous one completed).
// ---------------------------------------------------------------------------
static __global__ void ggml_cuda_ar_kernel_3r_ingraph_f32(
        const float *         __restrict__ sendbuf,
        float *               __restrict__ recvbuf,
        float *               __restrict__ host_self,
        const float *         __restrict__ host_peer1,
        const float *         __restrict__ host_peer2,
        float *               __restrict__ host_out_a,
        float *               __restrict__ host_out_f,
        const float *         __restrict__ host_in_a,
        const float *         __restrict__ host_in_f,
        int                   ne,
        int                   role,
        int *                 arr_base,
        unsigned int *        gen_ctr,
        int                   spin_ns,
        int                   fake_hang) {

    // 16B vector unit (Volta+): 4 F32 wire elements.
    constexpr int ELEMS_PER_VEC = ggml_cuda_get_max_cpy_bytes() / sizeof(float);
    constexpr int ARRIVAL_INTS  = (int)(GGML_CUDA_AR_ARRIVAL_STRIDE / sizeof(int));
    constexpr int GROUP_INTS    = GGML_CUDA_AR_KERNEL_BLOCKS * ARRIVAL_INTS;

    const int bid  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int nt   = blockDim.x;
    const int gtid = bid * nt + tid;
    const int gnt  = GGML_CUDA_AR_KERNEL_BLOCKS * nt;

    // Runtime token (see kernel header): this block's generation.  Only
    // thread 0 uses it (signal/spin below), so no block broadcast is
    // needed.  Single-writer RMW (see kernel header): volatile keeps the
    // compiler from caching the word.
    int token = 0;
    if (tid == 0) {
        volatile unsigned int * gword =
            reinterpret_cast<volatile unsigned int *>(gen_ctr + bid);
        const unsigned int n = *gword;
        *gword = n + 1;
        token = (int) n + 1;
    }

    int * arr1 = arr_base + 0 * GROUP_INTS;
    int * arr2 = arr_base + 1 * GROUP_INTS;
    int * arrA = arr_base + 2 * GROUP_INTS;
    int * arrF = arr_base + 3 * GROUP_INTS;

    const int count_vec = ne / ELEMS_PER_VEC;
    const int tail      = count_vec * ELEMS_PER_VEC;

    if (role != 0) {
        // ---------------- spoke (R1 / R2) ----------------
        // Round A: D2H the own F32 stripe to pinned host_self (raw F32).
        {
            float wire[ELEMS_PER_VEC];
            for (int i = gtid; i < count_vec; i += gnt) {
                const int off = i * ELEMS_PER_VEC;
                #pragma unroll
                for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                    wire[k] = sendbuf[off + k];
                }
                ggml_cuda_memcpy_1<sizeof(wire)>(&host_self[off], wire);
            }
            if (bid == 0 && tid < ne - tail) {
                host_self[tail + tid] = sendbuf[tail + tid];
            }
        }

        __threadfence_system();
        __syncthreads();

        // Signal round A, then spin for the hub's round-B token.
        if (tid == 0) {
            int *       self_slot = (role == 1 ? arr1 : arr2) + bid * ARRIVAL_INTS;
            const int * wait_slot = (role == 1 ? arrA : arrF) + bid * ARRIVAL_INTS;

            if (!fake_hang) {
                ggml_cuda_ar_signal_set(self_slot, token);
                __threadfence_system(); // make our signal visible system-wide
            }

            while (ggml_cuda_ar_signal_get(wait_slot) != token) {
#ifdef GGML_USE_HIP
                // Equals ~100ns at 2500 MHz (sleeps for n * [1,64] clock cycles)
                __builtin_amdgcn_s_sleep(4);
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
                __nanosleep(spin_ns);
#else
                NO_DEVICE_CODE;
#endif
            }
        }

        __syncthreads();

        // Acquire the hub's hostA/hostF writes (this block's stripe).
        __threadfence_system();

        // Round B: R1 = R1 + hostA (acc0); R2 = hostF (raw copy).
        if (role == 1) {
            float wire[ELEMS_PER_VEC];
            for (int i = gtid; i < count_vec; i += gnt) {
                const int off = i * ELEMS_PER_VEC;
                ggml_cuda_memcpy_1<sizeof(wire)>(wire, &host_in_a[off]);
                #pragma unroll
                for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                    recvbuf[off + k] = sendbuf[off + k] + wire[k];
                }
            }
            if (bid == 0 && tid < ne - tail) {
                recvbuf[tail + tid] = sendbuf[tail + tid] + host_in_a[tail + tid];
            }
        } else {
            float wire[ELEMS_PER_VEC];
            for (int i = gtid; i < count_vec; i += gnt) {
                const int off = i * ELEMS_PER_VEC;
                ggml_cuda_memcpy_1<sizeof(wire)>(wire, &host_in_f[off]);
                ggml_cuda_memcpy_1<sizeof(wire)>(&recvbuf[off], wire);
            }
            if (bid == 0 && tid < ne - tail) {
                recvbuf[tail + tid] = host_in_f[tail + tid];
            }
        }
    } else {
        // ---------------- hub (R0) ----------------
        // Spin for both spokes' round-A tokens (per-block slots).
        if (tid == 0) {
            const int * s1 = arr1 + bid * ARRIVAL_INTS;
            const int * s2 = arr2 + bid * ARRIVAL_INTS;
            while (ggml_cuda_ar_signal_get(s1) != token ||
                   ggml_cuda_ar_signal_get(s2) != token) {
#ifdef GGML_USE_HIP
                __builtin_amdgcn_s_sleep(4);
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
                __nanosleep(spin_ns);
#else
                NO_DEVICE_CODE;
#endif
            }
        }

        __syncthreads();

        // Acquire both spokes' host1/host2 writes (this block's stripe).
        __threadfence_system();

        // Read both spokes' stripes over PCIe, compute acc0 = R0 + R2 and
        // final = acc0 + R1 (stock butterfly accumulation order), D2H both
        // to pinned hostA/hostF, write final in place.
        {
            float v1[ELEMS_PER_VEC], v2[ELEMS_PER_VEC];
            for (int i = gtid; i < count_vec; i += gnt) {
                const int off = i * ELEMS_PER_VEC;
                #pragma unroll
                for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                    v1[k] = host_peer1[off + k];
                    v2[k] = host_peer2[off + k];
                }
                float acc[ELEMS_PER_VEC], fin[ELEMS_PER_VEC];
                #pragma unroll
                for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                    acc[k] = sendbuf[off + k] + v2[k];
                    fin[k] = acc[k] + v1[k];
                }
                ggml_cuda_memcpy_1<sizeof(acc)>(&host_out_a[off], acc);
                ggml_cuda_memcpy_1<sizeof(fin)>(&host_out_f[off], fin);
                #pragma unroll
                for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                    recvbuf[off + k] = fin[k];
                }
            }
            if (bid == 0 && tid < ne - tail) {
                const int off = tail + tid;
                const float acc = sendbuf[off] + host_peer2[off];
                const float fin = acc + host_peer1[off];
                host_out_a[off] = acc;
                host_out_f[off] = fin;
                recvbuf[off] = fin;
            }
        }

        __threadfence_system();
        __syncthreads();

        // Signal round B: this block's acc0 / final stripes are system-visible.
        if (tid == 0) {
            ggml_cuda_ar_signal_set(arrA + bid * ARRIVAL_INTS, token);
            __threadfence_system();
            ggml_cuda_ar_signal_set(arrF + bid * ARRIVAL_INTS, token);
            __threadfence_system();
        }
    }
}

// ---------------------------------------------------------------------------
// Pipeline structure
// ---------------------------------------------------------------------------

// Number of slots in the event / arrival ring.  Phase 1.5 (S4): 16 slots.
// The pool-wraparound fence in acquire_slot waits for the last launch that
// used a slot (POOL_SIZE chunks ago); a deeper pool lets the host enqueue
// further ahead of the GPU under WDDM, where per-submission latency is the
// dominant cost (Phase 0: ~200us/AR residual on the sniper 3-rank path).
// Two slots is the lockstep minimum (peer has consumed slot N%2 by AR N);
// 16 keeps all slot-indexed allocations small (arrival3 = 32 KB,
// host3_decode = 4 x 16 x 4 MB = 256 MB pinned).
static constexpr int GGML_CUDA_AR_POOL_SIZE = 16;

// Maximum wire bytes (per GPU) handled by one chunked kernel launch: the
// largest decode AllReduce (GGML_AR_QWEN_MAX_TOK tokens of BF16 wire).
// Larger ARs are reduced by issuing multiple chunked launches.
static constexpr size_t GGML_CUDA_AR_MAX_BYTES = GGML_AR_DECODE_WIRE_MAX; // 80 KB

// Copy-engine path: largest wire size accepted per call; sets the host_large /
// dev_tmp allocation size.  Exactly the largest prefill AllReduce
// (GGML_AR_QWEN_UBATCH_MAX tokens of BF16 wire).
static constexpr size_t GGML_CUDA_AR_COPY_MAX_BYTES = GGML_AR_PREFILL_WIRE_MAX; // 20 MB

// Max copy chunks per call: 20 MB slab / 1 MB fixed chunk.
static constexpr int GGML_CUDA_AR_COPY_MAX_CHUNKS =
    static_cast<int>((GGML_CUDA_AR_COPY_MAX_BYTES + GGML_AR_COPY_CHUNK - 1) / GGML_AR_COPY_CHUNK);

struct ggml_cuda_ar_event_slot {
    cudaEvent_t app = nullptr;  // upstream computation complete
    cudaEvent_t cpy[GGML_CUDA_AR_COPY_MAX_CHUNKS] = {};  // copy-engine D2H chunks complete
    cudaEvent_t h2d = nullptr;  // copy-engine H2Ds complete (handoff AR stream -> compute stream)
    cudaEvent_t ker = nullptr;  // AllReduce kernel complete
};

// Mapped pinned host allocation: cudaHostAlloc + cudaHostGetDevicePointer
// in one place, with the host handle preserved for cudaFreeHost.  Used where
// the CPU never touches the buffer -- only the device reads/writes via the
// mapped device pointer.  Required on systems where cudaDevAttrCanUseHost-
// PointerForRegisteredMem is 0 and the host pointer can't be used as a
// device pointer.
struct ggml_cuda_ar_host_mapping {
    uint8_t * host = nullptr;   // cudaFreeHost handle; also the H-side ptr for cudaMemcpyAsync
    uint8_t * dev  = nullptr;   // device-side pointer for kernels / cudaMemset

    cudaError_t alloc(size_t bytes) {
        cudaError_t rc = cudaHostAlloc(reinterpret_cast<void **>(&host), bytes,
                                       cudaHostAllocPortable | cudaHostAllocMapped);
        if (rc != cudaSuccess) {
            host = nullptr;
            return rc;
        }
        rc = cudaHostGetDevicePointer(reinterpret_cast<void **>(&dev), host, 0);
        if (rc != cudaSuccess) {
            CUDA_CHECK(cudaFreeHost(host));
            host = nullptr;
            dev  = nullptr;
        }
        return rc;
    }

    void free() {
        if (host) {
            CUDA_CHECK(cudaFreeHost(host));
            host = nullptr;
            dev  = nullptr;
        }
    }
};

// Round 7 (c): in-graph AR position.  One entry per distinct decode AR
// position (subgraph boundary x tensor element count) seen by the process:
// the per-rank tensor pointers + ne (the map key), the tensor element count,
// and the position's dedicated 4-buffer staging slab (lazy cudaHostAlloc at
// registration).  ne is part of the position identity (v0.4): the same
// compute-buffer slot (same tensor ptr) is reused by different n_batch
// shapes -- decode n_batch=2 -> ne=10240 and the final 1-token batch ->
// ne=5120 -- and those are distinct ARs with distinct baked kernels.
struct ggml_cuda_ar_ingraph_pos {
    // v0.7 (a) / v0.8 (b): STABLE position identity = (this rank's subgraph
    // cgraph pointer, ne).  The cgraph pointer (bcj.cgraphs[i].cgraph_main) is
    // invariant across re-captures -- the meta backend allocates it once and
    // re-capture only swaps the volatile `data` pointer -- so keying on it (not
    // `data`) makes in-graph AR re-capture-safe: the same logical AR always
    // hits the same position, the table stays bounded, and the per-position
    // gen_ctr/arrival rings never desync (the v0.6 unbounded-growth + desync
    // root cause of T25a-2).  v0.8 adds ne to the key: the SAME ggml_cgraph is
    // captured for several batch sizes (T26a: ne in {5120,10240,20480}), and
    // keying on cgraph alone let a different-ne re-capture reuse the wrong
    // position (append skipped the bake, the ne-blind gate no-oped) -> AR never
    // reduced -> garbage decode.
    const void  * cgraph_id[GGML_CUDA_MAX_DEVICES] = {};
    const float * data[GGML_CUDA_MAX_DEVICES] = {};   // volatile AR ptr (updated on re-capture)
    int64_t       ne = 0;
    ggml_cuda_ar_host_mapping slab[4];
};

// v0.7 (a) / v0.8 (b): the (tensor ptr, ne, rank) position key + hash were
// removed.  The position identity is now the STABLE per-rank subgraph cgraph
// pointer (ggml_cuda_ar_ingraph_pos::cgraph_id) PLUS ne (v0.8) -- the volatile
// tensor pointer is no longer part of the identity (it changes on every
// re-capture, which made the v0.6 (ptr, ne, rank) key grow unboundedly and
// desync the gen_ctr/arrival rings, T25a-2); ne is added because one ggml_cgraph
// is captured for several batch sizes (T26a ne-collision).

struct ggml_cuda_ar_pipeline {
    int      n_devices;
    int      devices[GGML_CUDA_MAX_DEVICES];
    size_t   buf_bytes;    // wire bytes per device per slot in host_buf[] (sniper: 80 KB)
    size_t   copy_bytes;   // wire bytes per device in host_large[] / dev_tmp[] (sniper: 20 MB)
    uint64_t call_count;

    // Per-device resources.
    ggml_cuda_ar_host_mapping host_buf[GGML_CUDA_MAX_DEVICES];   // pinned staging (chunked kernel)
    ggml_cuda_ar_host_mapping host_large[GGML_CUDA_MAX_DEVICES]; // pinned staging (copy-engine)
    char *                    dev_tmp[GGML_CUDA_MAX_DEVICES];    // device scratch for copy-engine path
    cudaStream_t             streams[GGML_CUDA_MAX_DEVICES];   // non-blocking
    ggml_cuda_ar_event_slot  ev_pool[GGML_CUDA_MAX_DEVICES][GGML_CUDA_AR_POOL_SIZE];

    // Copy-engine: per-device "I finished reading my peer's host_large"
    // event.  Indexed by RECORDER device.  Recorded same-device on streams[i]
    // after stage 2's last H2D from host_large[peer].  Waited cross-device
    // by peer's stage-1 stream before the next AR overwrites host_large[peer].
    cudaEvent_t              host_large_read_done[GGML_CUDA_MAX_DEVICES];
    bool                     host_large_read_done_valid;

    // Copy-engine: per-device "my add_kernel is done with dev_tmp" event.
    // Recorded on the compute stream after each add_kernel; the AR stream
    // waits on it before the next copy_impl's H2D overwrites dev_tmp.  Lets us
    // single-buffer dev_tmp despite add_kernel running on a separate stream.
    cudaEvent_t              dev_tmp_kernel_done[GGML_CUDA_MAX_DEVICES];
    bool                     dev_tmp_kernel_done_valid;

    // N=3 (S4 Phase 1): 2-round hub-and-spoke, F32 wire for all sizes.
    //   host3_decode[0] = host1 (R1 D2H), [1] = host2 (R2 D2H),
    //   [2] = hostA (hub acc0 D2H), [3] = hostF (hub final D2H);
    //   POOL_SIZE-deep ring, buf3_bytes per slot (slot * buf3_bytes offset).
    //   arrival3: 4 groups x POOL_SIZE x BLOCKS x ARRIVAL_STRIDE --
    //   group 0 = R1 round A, 1 = R2 round A, 2 = hub acc0, 3 = hub final.
    //   wd_ev3: watchdog completion events per rank -- UNUSED since the
    //   round-3 pure-CPU watchdog (Test A''); kept allocated only so the
    //   init/free paths stay unchanged.
    // Allocated only when n_devices == 3.
    ggml_cuda_ar_host_mapping host3_decode[4];
    ggml_cuda_ar_host_mapping arrival3;
    size_t   buf3_bytes;
    // S4 Phase 2 (opt-in): GGML_CUDA_AR_BF16_PREFILL=1 routes N=3 prefill-sized
    // ARs (F32 nbytes >= GGML_AR3_BF16_PREFILL_MIN_BYTES) to a BF16-wire
    // hub-and-spoke variant (halves the PCIe bytes); decode stays on F32.
    bool     bf16_prefill = false;
    cudaEvent_t wd_ev3[GGML_CUDA_MAX_DEVICES] = {};

    // Round 7 (c): in-graph AR (decode-only; see ggml_cuda_ar_kernel_3r_ingraph_f32).
    //   ingraph_on: GGML_CUDA_AR_INGRAPH=1 (opt-in; default 0 = unchanged).
    //   ingraph_mode[rank]: 0 = DIRECT (host-eager AR), 1 = CAPTURE, 2 = REPLAY
    //     -- set per rank by ggml_backend_cuda_graph_compute before each
    //     subgraph compute; the no-op gate in ggml_cuda_ar_allreduce fires
    //     only when every rank is in CAPTURE or REPLAY for a baked AR.
    //   ingraph_pos: position table, keyed by the STABLE per-rank (cgraph
    //     pointer, ne) (v0.7/v0.8) -> position; registered by
    //     ggml_cuda_ar_allreduce on the first (DIRECT) call for a tensor set,
    //     and per-rank by the capture append (register-then-bake).  Re-capture
    //     of the same (cgraph, ne) reuses the position (only refreshes the data
    //     ptr); a different ne for the same cgraph is a distinct position.
    //   gen_ctr: mapped-pinned u32 per (position, role, block) -- 24 words
    //     per position (3 roles x 8 blocks); the in-graph kernel's token
    //     source; zeroed at init, the CPU never touches it.
    //   arrival_ingraph: mapped-pinned arrival ring, 4 groups x 8 blocks x
    //     ARRIVAL_STRIDE per position; zeroed at init, CPU never touches it.
    bool      ingraph_on;
    int       ingraph_mode[GGML_CUDA_MAX_DEVICES];
    std::vector<ggml_cuda_ar_ingraph_pos> ingraph_pos;
    // v0.7 (a): most recent subgraph cgraph pointer per rank, published by
    // ggml_cuda_ar_ingraph_set_mode before each subgraph compute; the gate +
    // DIRECT register use it as the stable position identity (see pos struct).
    const void * ingraph_cgraph_id[GGML_CUDA_MAX_DEVICES] = {};
    ggml_cuda_ar_host_mapping gen_ctr;
    ggml_cuda_ar_host_mapping arrival_ingraph;
    bool      ingraph_exhausted_logged;

    // T25a-1: in-graph VERIFY canary (opt-in; GGML_CUDA_AR_INGRAPH_VERIFY=1).
    // The in-graph gate below runs on the host for EVERY in-graph decode AR
    // (128/token, DIRECT/CAPTURE/REPLAY alike), so it is a reliable per-AR
    // host hook.  On an idle->resume transition (gap between verify-eligible
    // gate calls > verify_gap_s) we dump the host-mapped gen_ctr /
    // arrival_ingraph token-protocol state: S0 at the transition, then S1/S2
    // at +1s/+2s, so the agent can tell whether gen_ctr is ADVANCING
    // (mapping intact -> /// is the data path, H1c), FROZEN (stale baked
    // device pointer -> H1a), or RESET (token desync -> H1b).  Default off.
    bool      verify_on;
    double    verify_gap_s;
    double    verify_last_t;
    double    verify_next_dump_t;
    int       verify_cycle_dumped;
    int       verify_total_dumped;
    bool      verify_prev_all_baked;   // v0.6: last all_baked (EVICT hook state)

    // Arrival ring: ARRIVAL_STRIDE bytes between adjacent ints.  Mapped pinned
    // memory; CPU never reads/writes -- only the kernel and cudaMemset.
    // Use ggml_cuda_ar_arrival_ptr() to index.
    ggml_cuda_ar_host_mapping arrival;

    // Host-side WDDM TDR watchdog (sniper, S2.2c; pure-CPU timer since
    // Test B round 2; depth-counted regions since round 4).  wd_depth > 0
    // means "the main thread is inside an armed host-blocking CUDA region
    // and may be blocked in a CUDA driver call (pool fence, kernel launch,
    // graph launch, copy-engine wait, stream sync)".  Regions: the AR
    // dispatch (budget = wd_budget_ms), the whole forward pass
    // (ggml_backend_cuda_graph_compute, same budget), and the stream
    // sync (ggml_backend_cuda_synchronize, 10x the AR budget -- a
    // legitimate 2048-token prefill ubatch drains in ~4s).  Round 3 armed
    // only the AR dispatch: the fake-hang server hung in a compute launch
    // AFTER the AR call had returned (scope already disarmed) and the
    // watchdog never fired (Test B'').  Round 4 widens arming to the
    // forward pass via a depth counter so nested regions compose.  It is
    // deliberately NOT an "AR in flight on the stream" flag: that wording
    // (round 2, armed at publish) left the flag set after a burst's last
    // AR and false-fired on a healthy idle server 518ms later (Test A'').
    // The watchdog thread times the regions with no CUDA calls, so a hung
    // GPU cannot block the detector.  wd_budget_ms == 0 disables it
    // (legacy: WDDM TDR at TdrDelay=96s is the only backstop) -- control
    // experiment only.
    int       wd_budget_ms;
    int       wd_spin_ns;
    int       wd_fake_hang;
    int       wd_hang_exit;
    std::mutex    wd_mu;             // guards wd_depth/wd_t0/wd_budget_armed_ms
    int         wd_depth;            // armed regions the main thread is in
    long long   wd_budget_armed_ms;  // min budget of the armed regions
    cudaEvent_t wd_ev;               // UNUSED since the round-3 pure-CPU watchdog (Test A'')
    std::chrono::steady_clock::time_point wd_t0;
    bool      degraded;
    bool      wd_stop;
    std::thread wd_thread;
};

// Round 4 (2026-10-29): process-wide pipeline pointer so that CUDA regions
// OUTSIDE the AR dispatch (graph compute, stream sync in ggml-cuda.cu) can
// arm the watchdog without a pipeline argument.  One pipeline per process
// (sniper); set at the end of a successful init, cleared at free (after the
// watchdog thread join) so no live thread can dereference it.
static ggml_cuda_ar_pipeline * g_ar_wd_pipeline = nullptr;

// Round 9 (2026-11-02): process-wide per-token heartbeat + stage + active,
// checked by the watchdog thread to catch a hang in ANY region (incl. the
// per-token D2H extract / blocking sync at wd_depth==0 -- the T27d-3
// silent-death blind spot).  Updated by the llama-server decode loop
// (heartbeat/active) and ggml-cuda.cu (stage).  Pure atomics: the watchdog
// thread reads them CUDA-free, so a hung GPU cannot block the detector.
static std::atomic<long long> g_ar_heartbeat_ms{0};
static std::atomic<int>       g_ar_stage{0};
static std::atomic<bool>      g_ar_active{false};
static long long              g_ar_hb_budget_ms = 5000;

extern "C" void ggml_cuda_ar_heartbeat_update() {
    g_ar_heartbeat_ms.store(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count(),
        std::memory_order_release);
}
extern "C" void ggml_cuda_ar_stage_set(int stage) {
    g_ar_stage.store(stage, std::memory_order_relaxed);
}
extern "C" void ggml_cuda_ar_set_active(bool active) {
    g_ar_active.store(active, std::memory_order_relaxed);
}
extern "C" const char * ggml_cuda_ar_stage_name(int stage) {
    switch (stage) {
        case 0: return "IDLE";
        case 1: return "PREFILL";
        case 2: return "FORWARD";
        case 3: return "AR_DISPATCH";
        case 4: return "SYNC";
        case 5: return "D2H";
        case 6: return "D2H_DONE";
        default: return "?";
    }
}

static void ggml_cuda_ar_wd_arm(ggml_cuda_ar_pipeline * p, int budget_ms) {
    if (p == nullptr || p->wd_budget_ms <= 0 || budget_ms <= 0) {
        return;
    }
    std::lock_guard<std::mutex> lk(p->wd_mu);
    if (p->wd_depth == 0) {
        p->wd_t0 = std::chrono::steady_clock::now();
        p->wd_budget_armed_ms = budget_ms;
    } else if (budget_ms < p->wd_budget_armed_ms) {
        p->wd_budget_armed_ms = budget_ms;
    }
    ++p->wd_depth;
}

static void ggml_cuda_ar_wd_disarm(ggml_cuda_ar_pipeline * p) {
    if (p == nullptr || p->wd_budget_ms <= 0) {
        return;
    }
    std::lock_guard<std::mutex> lk(p->wd_mu);
    if (p->wd_depth > 0) {
        --p->wd_depth;
    }
}

ggml_cuda_ar_wd_scope::ggml_cuda_ar_wd_scope(int budget_ms) {
    ggml_cuda_ar_wd_arm(g_ar_wd_pipeline, budget_ms);
}
ggml_cuda_ar_wd_scope::~ggml_cuda_ar_wd_scope() {
    ggml_cuda_ar_wd_disarm(g_ar_wd_pipeline);
}
int ggml_cuda_ar_wd_budget_ms() {
    return g_ar_wd_pipeline != nullptr ? g_ar_wd_pipeline->wd_budget_ms : 0;
}

// Base pointer for the (slot, rank) per-block token block.  The kernel adds
// blockIdx.x * (ARRIVAL_STRIDE/sizeof(int)) internally to land on its own slot.
static int * ggml_cuda_ar_arrival_ptr(const ggml_cuda_ar_pipeline * p, int slot, int rank) {
    const size_t offset = ((size_t)slot * p->n_devices + rank) *
                          GGML_CUDA_AR_KERNEL_BLOCKS * GGML_CUDA_AR_ARRIVAL_STRIDE;
    return reinterpret_cast<int *>(p->arrival.dev + offset);
}


static uint64_t ggml_cuda_ar_env_u64(const char * name, uint64_t default_value) {
    const char * value = getenv(name);
    if (value == nullptr || value[0] == '\0') {
        return default_value;
    }

    char * end = nullptr;
    const unsigned long long parsed = strtoull(value, &end, 10);
    return end != value ? (uint64_t) parsed : default_value;
}

struct ggml_cuda_ar_slot_info {
    int slot;
    int token;
};

// S4 Phase 1.5 (Test B fix): hang-terminate path used by the pure-CPU
// watchdog thread (round 5, 2026-10-29: the main thread's pool-fence
// backstop was removed -- see ggml_cuda_ar_acquire_slot).  Uses
// TerminateProcess, not _exit: S3b showed the process survives _exit under
// WDDM (runtime cleanup on exit blocks on the hung GPU; the process lives
// until a manual Task-Manager kill -- which is exactly what
// TerminateProcess does, and that one works).
// Persist a watchdog fire message to a dedicated crash file, flushed to
// disk, BEFORE TerminateProcess.  T27d-4a (v0.9.3, 8hr run) showed the
// GGML_LOG/stdio buffer is lost when TerminateProcess kills the process
// (only a truncated timestamp survived in the main log) -- fflush
// (stdout/stderr) is not enough because GGML_LOG is not the stdout path
// and the kernel write can be cut off.  A dedicated file with an explicit
// fflush+fclose guarantees the fire message (stage, budget, elapsed)
// reaches disk independent of the stdio buffer.
static void ggml_cuda_ar_crash_persist(const char * where, long long elapsed_ms,
                                       int budget_ms, const char * fire_detail) {
#ifdef _WIN32
    // Fixed name (single llama-server process, slot=1 setup).  Append mode
    // so repeated fires accumulate; the main log holds the wall-clock context.
    FILE * cf = fopen("ar_watchdog_crash.txt", "a");
    if (!cf) {
        return;
    }
    fprintf(cf, "[WDDM-TDR-WATCHDOG-FIRE] where=%s elapsed=%lldms budget=%dms | %s\n",
            where, elapsed_ms, budget_ms,
            (fire_detail && fire_detail[0]) ? fire_detail : "(no detail)");
    fflush(cf);
    fclose(cf);
#else
    (void) where; (void) elapsed_ms; (void) budget_ms; (void) fire_detail;
#endif
}

static void ggml_cuda_ar_hang_terminate(ggml_cuda_ar_pipeline * p, const char * where,
                                        long long elapsed_ms, const char * fire_detail) {
    p->degraded = true;
    GGML_LOG_ERROR("%s: WDDM TDR WATCHDOG: AllReduce hang detected at %s "
                   "(elapsed=%lldms, budget=%dms). self-terminating "
                   "(TerminateProcess 70); supervisor should restart\n",
                   __func__, where, elapsed_ms, p->wd_budget_ms);
    // Persist the fire message to a dedicated crash file BEFORE terminating
    // (the GGML_LOG/stdio buffer is lost when TerminateProcess kills the
    // process -- T27d-4a left only a truncated timestamp).
    ggml_cuda_ar_crash_persist(where, elapsed_ms, p->wd_budget_ms, fire_detail);
    // Flush before TerminateProcess (the buffered log would otherwise be lost).
    fflush(stdout);
    fflush(stderr);
#ifdef _WIN32
    if (TerminateProcess(GetCurrentProcess(), 70) == 0) {
        abort();
    }
#else
    _exit(70);
#endif
    abort(); // unreachable
}

static ggml_cuda_ar_slot_info ggml_cuda_ar_acquire_slot(ggml_cuda_ar_pipeline * p) {
    const int  slot        = static_cast<int>(p->call_count % GGML_CUDA_AR_POOL_SIZE);
    const bool pool_lapped = p->call_count >= GGML_CUDA_AR_POOL_SIZE;
    p->call_count++;

    if (pool_lapped) {
        // Plain cudaEventSynchronize (round 5, 2026-10-29): the deadline-poll
        // fence (round 1) and its spin-then-sleep variant (rounds 2-4)
        // existed because the watchdog thread itself made CUDA calls and
        // could die alongside the main thread under a WDDM hang, so the
        // main thread's fence had to double as a hang detector.  Since
        // round 2 the watchdog thread is CUDA-free (pure-CPU steady_clock
        // timer), and Test B''' (T16) proved it fires (elapsed=531ms) while
        // the main thread is blocked in a CUDA call.  The main thread can
        // therefore block here safely: acquire_slot runs inside
        // ggml_cuda_ar_allreduce's ggml_cuda_ar_wd_scope (armed, budget =
        // wd_budget_ms), and the pure-CPU watchdog TerminateProcess's the
        // process at the deadline.  The spin-then-sleep fence cost
        // ~3ms/token (fences landing just past the 400us spin window paid
        // the full 1.5ms Sleep quantum): Test A'''' (T15) decode 29.79
        // t/s vs 32.76 t/s on the T08 build with this exact sync fence.
        for (int i = 0; i < p->n_devices; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaEventSynchronize(p->ev_pool[i][slot].ker));
        }
        // (The watchdog flag is NOT cleared here: ggml_cuda_ar_wd_scope
        // arms/disarms it around the whole AR call.  Clearing mid-call
        // would open a window in which a launch blocked after the fence
        // would go untimed.)
    }

    return { slot, (int) p->call_count };
}

static void ggml_cuda_ar_wait_for_compute(
        ggml_cuda_ar_pipeline * p, ggml_backend_cuda_context * cuda_ctx, int rank, int slot) {
    ggml_cuda_ar_event_slot & ev = p->ev_pool[rank][slot];
    CUDA_CHECK(cudaEventRecord(ev.app, cuda_ctx->stream()));
    CUDA_CHECK(cudaStreamWaitEvent(p->streams[rank], ev.app));
}

// ---------------------------------------------------------------------------
// Init / free
// ---------------------------------------------------------------------------

ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_init(const int * devices, size_t n_devices) {

    if (n_devices != 2 && n_devices != 3) {
        GGML_LOG_DEBUG("%s: internal AllReduce only supports n_devices=2 or 3 (got %zu); "
                       "falling back\n", __func__, n_devices);
        return nullptr;
    }

    if (n_devices == 3) {
        // A/B switch: GGML_CUDA_AR3=0 disables the 3-GPU sniper path so the
        // meta butterfly runs instead (S4 acceptance comparison).
        const char * ar3 = getenv("GGML_CUDA_AR3");
        if (ar3 != nullptr && strcmp(ar3, "0") == 0) {
            GGML_LOG_WARN("%s: GGML_CUDA_AR3=0 -- 3-GPU sniper AllReduce disabled; "
                          "falling back to meta butterfly\n", __func__);
            return nullptr;
        }
    }

    // The chunked kernel uses __nanosleep (NVIDIA, sm70+) or
    // __builtin_amdgcn_s_sleep (AMD).
    for (size_t i = 0; i < n_devices; ++i) {
        const int cc = ggml_cuda_info().devices[devices[i]].cc;
        if (cc < GGML_CUDA_CC_VOLTA) {
            GGML_LOG_DEBUG("%s: internal AllReduce requires compute capability >= %d "
                           "(device %d has cc=%d); falling back\n",
                           __func__, GGML_CUDA_CC_VOLTA, devices[i], cc);
            return nullptr;
        }
    }

    auto * p = new ggml_cuda_ar_pipeline{};
    p->n_devices = n_devices;
    // Sniper: slab sizes are compile-time constants (GGML_AR_* defines at the
    // top of this file); no env-var overrides, no dynamic resizing.
    p->copy_bytes = GGML_CUDA_AR_COPY_MAX_BYTES;
    for (size_t i = 0; i < n_devices; ++i) {
        p->devices[i] = devices[i];
    }

    // Host-side WDDM TDR watchdog (sniper, S2.2c).
    // GGML_CUDA_AR_SPIN_BUDGET_MS=0 disables the host watchdog (legacy: the
    // WDDM TDR at ~2s is then the only backstop) -- control experiment.
    p->wd_budget_ms   = (int) ggml_cuda_ar_env_u64("GGML_CUDA_AR_SPIN_BUDGET_MS", GGML_AR_SPIN_BUDGET_MS);
    p->wd_spin_ns     = (int) ggml_cuda_ar_env_u64("GGML_CUDA_AR_SPIN_NS", GGML_AR_SPIN_NS);
    p->wd_fake_hang   = (int) ggml_cuda_ar_env_u64("GGML_CUDA_AR_FAKE_HANG", 0);
    p->wd_hang_exit   = (int) ggml_cuda_ar_env_u64("GGML_CUDA_AR_HANG_EXIT", 1);
    // S4 Phase 2 (opt-in): GGML_CUDA_AR_BF16_PREFILL=1 enables the BF16-wire
    // N=3 prefill path (halves the PCIe bytes on the latency-dominant prefill
    // AR).  Default 0 = unchanged production F32 path.
    p->bf16_prefill   = ggml_cuda_ar_env_u64("GGML_CUDA_AR_BF16_PREFILL", 0) != 0;
    // Round 9: global per-token heartbeat budget (ms).  Catches a hang in ANY
    // region (incl. the per-token D2H extract at wd_depth==0).  Gated on
    // g_ar_active to avoid idle false-fire.  5000ms default: healthy decode is
    // ~55ms/token, even the T27d-3 slowdown peak (~2500ms/token) stays under it.
    g_ar_hb_budget_ms = (long long) ggml_cuda_ar_env_u64("GGML_CUDA_AR_HEARTBEAT_BUDGET_MS", 5000);
    p->degraded             = false;
    p->wd_stop              = false;
    p->wd_depth             = 0;
    p->wd_budget_armed_ms   = 0;
    p->wd_ev                = nullptr;

    // Per-device streams and event pools.
    for (size_t i = 0; i < n_devices; ++i) {
        ggml_cuda_set_device(p->devices[i]);

        cudaStream_t stream = nullptr;
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaStreamCreateWithFlags failed for device %d\n",
                           __func__, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
        p->streams[i] = stream;

        for (int s = 0; s < GGML_CUDA_AR_POOL_SIZE; ++s) {
            bool ok =
                cudaEventCreateWithFlags(&p->ev_pool[i][s].app, cudaEventDisableTiming) == cudaSuccess &&
                cudaEventCreateWithFlags(&p->ev_pool[i][s].h2d, cudaEventDisableTiming) == cudaSuccess &&
                cudaEventCreateWithFlags(&p->ev_pool[i][s].ker, cudaEventDisableTiming) == cudaSuccess;
            for (int c = 0; ok && c < GGML_CUDA_AR_COPY_MAX_CHUNKS; ++c) {
                ok = cudaEventCreateWithFlags(&p->ev_pool[i][s].cpy[c], cudaEventDisableTiming) == cudaSuccess;
            }
            if (!ok) {
                GGML_LOG_ERROR("%s: cudaEventCreate failed for device %d slot %d\n",
                               __func__, p->devices[i], s);
                ggml_cuda_ar_pipeline_free(p);
                return nullptr;
            }
        }

        if (cudaEventCreateWithFlags(&p->host_large_read_done[i], cudaEventDisableTiming) != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaEventCreate for host_large_read_done failed for device %d\n",
                           __func__, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
        if (cudaEventCreateWithFlags(&p->dev_tmp_kernel_done[i], cudaEventDisableTiming) != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaEventCreate for dev_tmp_kernel_done failed for device %d\n",
                           __func__, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
    }

    // Watchdog completion event -- UNUSED since the round-3 pure-CPU
    // watchdog (Test A''): created for path stability, no longer recorded
    // or polled (the watchdog times the call-scope flag, no CUDA calls).
    // S2.2c history: these replaced the kernel-side hang word, which the
    // host never saw under WDDM.
    if (cudaEventCreateWithFlags(&p->wd_ev, cudaEventDisableTiming) != cudaSuccess) {
        GGML_LOG_ERROR("%s: cudaEventCreate for watchdog event failed\n", __func__);
        ggml_cuda_ar_pipeline_free(p);
        return nullptr;
    }

    if (n_devices == 2) {
        // Arrival ring: cache-line padded so each GPU's int is on its own line.
        const size_t arrival_bytes =
            (size_t)GGML_CUDA_AR_POOL_SIZE * n_devices *
            GGML_CUDA_AR_KERNEL_BLOCKS * GGML_CUDA_AR_ARRIVAL_STRIDE;
        if (p->arrival.alloc(arrival_bytes) != cudaSuccess) {
            GGML_LOG_ERROR("%s: alloc for arrival ring failed (%zu bytes)\n",
                           __func__, arrival_bytes);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
        ggml_cuda_set_device(p->devices[0]);
        if (cudaMemset(p->arrival.dev, 0, arrival_bytes) != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaMemset for arrival ring failed (%zu bytes)\n",
                           __func__, arrival_bytes);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }

        // Per-device pinned staging buffers -- POOL_SIZE-deep ring so the chunked-
        // kernel can write the next slot's data while the peer is still reading
        // the previous slot's. Indexed by (slot * buf_bytes) at the call site.
        p->buf_bytes = GGML_CUDA_AR_MAX_BYTES;
        const size_t host_buf_total = (size_t) GGML_CUDA_AR_POOL_SIZE * p->buf_bytes;
        for (size_t i = 0; i < n_devices; ++i) {
            if (p->host_buf[i].alloc(host_buf_total) != cudaSuccess) {
                GGML_LOG_ERROR("%s: alloc for staging failed (%zu bytes)\n",
                               __func__, host_buf_total);
                ggml_cuda_ar_pipeline_free(p);
                return nullptr;
            }
        }

        // Copy-engine path: pinned host staging + device scratch, sized for the
        // largest tensor we accept on this path (GGML_CUDA_AR_COPY_MAX_BYTES).
        // dev_tmp is single-buffered; cross-AR safety is enforced by an explicit
        // cross-stream wait in copy_impl on the prior AR's add_kernel-done event.
        for (size_t i = 0; i < n_devices; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            if (p->host_large[i].alloc(p->copy_bytes) != cudaSuccess) {
                GGML_LOG_ERROR("%s: alloc for large staging failed (%zu bytes)\n",
                               __func__, p->copy_bytes);
                ggml_cuda_ar_pipeline_free(p);
                return nullptr;
            }
            if (cudaMalloc(reinterpret_cast<void **>(&p->dev_tmp[i]), p->copy_bytes) != cudaSuccess) {
                GGML_LOG_ERROR("%s: cudaMalloc for copy scratch failed (%zu bytes) on device %d\n",
                               __func__, p->copy_bytes, p->devices[i]);
                ggml_cuda_ar_pipeline_free(p);
                return nullptr;
            }
        }
    } else {
        // N=3 (S4 Phase 1): hub-and-spoke staging.  Four POOL_SIZE-deep pinned
        // rings -- host1/host2 (spoke D2H) and hostA/hostF (hub D2H) -- each
        // buf3_bytes per slot, plus the 4-group arrival ring and per-rank
        // watchdog events.  F32 wire for all sizes: decode ARs (<= 8 tokens)
        // fit in one chunk; prefill ARs are chunked at buf3_bytes.
        p->buf3_bytes = GGML_AR3_BUF_BYTES;
        const size_t host3_total = (size_t) GGML_CUDA_AR_POOL_SIZE * p->buf3_bytes;
        for (int g = 0; g < 4; ++g) {
            if (p->host3_decode[g].alloc(host3_total) != cudaSuccess) {
                GGML_LOG_ERROR("%s: alloc for 3-rank staging failed (%zu bytes, group %d)\n",
                               __func__, host3_total, g);
                ggml_cuda_ar_pipeline_free(p);
                return nullptr;
            }
        }
        const size_t arrival3_bytes =
            (size_t) GGML_CUDA_AR_POOL_SIZE * 4 *
            GGML_CUDA_AR_KERNEL_BLOCKS * GGML_CUDA_AR_ARRIVAL_STRIDE;
        if (p->arrival3.alloc(arrival3_bytes) != cudaSuccess) {
            GGML_LOG_ERROR("%s: alloc for 3-rank arrival ring failed (%zu bytes)\n",
                           __func__, arrival3_bytes);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
        ggml_cuda_set_device(p->devices[0]);
        if (cudaMemset(p->arrival3.dev, 0, arrival3_bytes) != cudaSuccess) {
            GGML_LOG_ERROR("%s: alloc for 3-rank arrival ring failed (%zu bytes)\n",
                           __func__, arrival3_bytes);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }

        // Round 7 (c): in-graph AR (opt-in).  The per-position staging
        // slabs are allocated lazily at registration (decode shapes only);
        // these two slabs cover the full position budget up front
        // (gen_ctr 48 KB, arrival ring 1 MB for 512 positions).
        const char * ingraph_env = getenv("GGML_CUDA_AR_INGRAPH");
        p->ingraph_on = (ingraph_env != nullptr && atoi(ingraph_env) == 1);
        for (int i = 0; i < GGML_CUDA_MAX_DEVICES; ++i) {
            p->ingraph_mode[i] = 0;
        }
        p->ingraph_exhausted_logged = false;
        if (p->ingraph_on) {
            const size_t gen_ctr_bytes = (size_t) GGML_CUDA_AR_INGRAPH_MAX_POS *
                                         3 * GGML_CUDA_AR_KERNEL_BLOCKS * sizeof(unsigned int);
            if (p->gen_ctr.alloc(gen_ctr_bytes) != cudaSuccess ||
                cudaMemset(p->gen_ctr.dev, 0, gen_ctr_bytes) != cudaSuccess) {
                GGML_LOG_ERROR("%s: in-graph gen_ctr alloc/memset failed (%zu bytes)\n",
                               __func__, gen_ctr_bytes);
                ggml_cuda_ar_pipeline_free(p);
                return nullptr;
            }
            const size_t arrival_ingraph_bytes = (size_t) GGML_CUDA_AR_INGRAPH_MAX_POS *
                                                 4 * GGML_CUDA_AR_KERNEL_BLOCKS *
                                                 GGML_CUDA_AR_ARRIVAL_STRIDE;
            if (p->arrival_ingraph.alloc(arrival_ingraph_bytes) != cudaSuccess ||
                cudaMemset(p->arrival_ingraph.dev, 0, arrival_ingraph_bytes) != cudaSuccess) {
                GGML_LOG_ERROR("%s: in-graph arrival ring alloc/memset failed (%zu bytes)\n",
                               __func__, arrival_ingraph_bytes);
                ggml_cuda_ar_pipeline_free(p);
                return nullptr;
            }

            // T25a-1: VERIFY canary (opt-in).  Default off = zero overhead.
            p->verify_on           = false;
            p->verify_gap_s        = 60.0;
            p->verify_last_t       = 0.0;
            p->verify_next_dump_t  = 0.0;
            p->verify_cycle_dumped = 0;
            p->verify_total_dumped = 0;
            p->verify_prev_all_baked = false;   // v0.6
            {
                const char * ve = getenv("GGML_CUDA_AR_INGRAPH_VERIFY");
                if (ve != nullptr && atoi(ve) == 1) {
                    p->verify_on = true;
                    const char * ge = getenv("GGML_CUDA_AR_INGRAPH_VERIFY_GAP_S");
                    if (ge != nullptr) {
                        const double g = atof(ge);
                        if (g > 0.0) {
                            p->verify_gap_s = g;
                        }
                    }
                    GGML_LOG_WARN("%s: [ingraph-verify] VERIFY canary ON (v0.8) "
                                  "(idle->resume gap threshold %.0fs; S0 at resume, "
                                  "S1/S2 at +1s/+2s; + EVICT dump on graph re-capture "
                                  "(all_baked true->false); reads host-mapped gen_ctr/"
                                  "arrival, no GPU calls)\n",
                                  __func__, p->verify_gap_s);
                }
            }
        }

        if (p->wd_budget_ms > 0) {
            for (int i = 0; i < 3; ++i) {
                // Events are bound to the CUDA context of the current device
                // at creation.  wd_ev3[i] is recorded on rank i's compute
                // stream and queried by the watchdog with devices[i] current,
                // so each event must be created with devices[i] current.
                ggml_cuda_set_device(p->devices[i]);
                if (cudaEventCreateWithFlags(&p->wd_ev3[i], cudaEventDisableTiming) != cudaSuccess) {
                    GGML_LOG_ERROR("%s: cudaEventCreate for 3-rank watchdog event failed (rank %d)\n",
                                   __func__, i);
                    ggml_cuda_ar_pipeline_free(p);
                    return nullptr;
                }
            }
        }
    }

    // Host watchdog thread (S2.2c): pure-CPU timer over the armed
    // host-blocking regions (round 4, 2026-10-29).  If the main thread
    // stays inside armed regions (AR dispatch, forward pass, stream sync)
    // for more than the smallest armed budget, the GPU command queue is
    // saturated by a hung AR kernel: log, mark the pipeline degraded, and
    // self-terminate (default) so an external supervisor can restart --
    // in-process CUDA recovery after a hang is out of scope (sniper).
    // Round 5 (2026-10-29): the main thread's pool fence reverted to a
    // plain cudaEventSynchronize (the spin-then-sleep fence cost
    // ~3ms/token -- T15 29.79 t/s vs T08 32.76 t/s), making this
    // watchdog the SOLE hang detector; its CUDA-free design is now load-
    // bearing (verified: T16 fired at 531ms while the main thread was
    // blocked in a CUDA call).
    // S2.2d: budget==0 fully disables the host watchdog (legacy TDR backstop)
    // -- fake_hang must NOT force it on, or the S3b' control (budget=0) is
    // masked.  fake_hang only makes the kernel really hang.
    if (p->wd_budget_ms > 0) {
        p->wd_thread = std::thread([p] {
            // WDDM (rounds 1-5, 2026-10-29): this thread must be CUDA-free.
            // Round 1 (warmup + cudaEventQuery polling) never fired in the
            // 3-rank fake_hang: while the GPUs are hung, driver calls from
            // other threads can block at the driver level (3-context
            // channel/context contention with the stuck submissions; the
            // 2-GPU S3b round did fire -- unreproducible without GPU
            // access).  Round 2 armed the flag at AR publish and cleared
            // it at the next AR's fence -- but that false-fired on a
            // healthy idle server: the last AR of a burst left the flag
            // armed, no next AR came, and this thread killed the server
            // 518ms later (Test A'').  Round 3 armed/disarmed around the
            // AR dispatch call only -- Test B'' showed that is too narrow:
            // with the queue saturated by a spinning AR kernel the main
            // thread blocked in a COMPUTE kernel launch after the AR call
            // had returned, the scope was already disarmed, and the
            // watchdog never fired.  Round 4 contract: wd_depth counts the
            // armed regions the main thread is in -- the AR dispatch
            // (budget = wd_budget_ms), the whole forward pass
            // (ggml_backend_cuda_graph_compute, same budget), and the
            // stream sync (ggml_backend_cuda_synchronize, 10x the budget
            // because a 2048-token prefill ubatch legitimately drains in
            // ~4s).  While wd_depth == 0 (idle server, between tokens) no
            // timer runs.  This thread stays a pure-CPU timer -- mutex +
            // steady_clock + sleep + TerminateProcess, none of which the
            // driver can block.
            GGML_LOG_WARN("%s: [watchdog] thread ready (n=%d, budget=%dms, poll=20ms, "
                          "pure-CPU timer, depth-counted regions: AR dispatch/forward=%dms, "
                          "sync=%dms)\n",
                          __func__, p->n_devices, p->wd_budget_ms, p->wd_budget_ms,
                          p->wd_budget_ms * 10);
            while (!p->wd_stop) {
                bool hang = false;
                bool hb_hang = false;
                long long elapsed_ms = 0;
                long long hb_age_ms = 0;
                int stage = g_ar_stage.load(std::memory_order_relaxed);
                {
                    std::lock_guard<std::mutex> lk(p->wd_mu);
                    if (p->wd_depth > 0) {
                        elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                         std::chrono::steady_clock::now() - p->wd_t0).count();
                        if (elapsed_ms > p->wd_budget_armed_ms) {
                            hang = true;
                        }
                    }
                }
                // Round 9 (2026-11-02): global per-token heartbeat -- catches a
                // hang in ANY region, including the per-token D2H extract /
                // blocking sync that sits at wd_depth==0 (the T27d-3 silent-death
                // blind spot the depth-counted check above never arms).  Gated on
                // g_ar_active (a slot is decoding) to avoid the round-2 Test A''
                // idle false-fire.  Pure atomic reads: no CUDA, a hung GPU cannot
                // block this detector.
                // v0.9.2 active-flag gate: only check the heartbeat when a
                // generation is ACTIVE. The server sets GGML_CUDA_AR_ACTIVE=1
                // (setenv) when a slot is processing, 0 when all slots idle.
                // Without this, the startup capture/warmup forward pass sets the
                // heartbeat, then the server idles (no prompt) -> heartbeat goes
                // stale -> false-fire (T27d-4a/4b both died ~20s after startup,
                // before any prompt). The env var is the cross-DLL bridge: the
                // server (llama-server-impl.dll) cannot call ggml-cuda functions
                // (no link), but setenv/getenv are CRT + same process.
                const char * ar_active_env = getenv("GGML_CUDA_AR_ACTIVE");
                const bool   ar_active     = (ar_active_env != nullptr && ar_active_env[0] == '1');
                // v0.9.3: track when a request became active (flag 0->1) and use
                // max(hb, active_start) as the heartbeat-age baseline. The
                // heartbeat may be stale from a startup warmup / an earlier
                // request; using active_start as the floor gives the watchdog the
                // full GGML_CUDA_AR_HEARTBEAT_BUDGET_MS from the request start
                // instead of firing immediately on the stale value (T27d-4c:
                // idled 88s OK, then the FIRST request fired ~29ms in because the
                // startup heartbeat was ~89s stale when the flag flipped 0->1).
                // When decode is running (hb fresh), hb > active_start so the
                // baseline is hb (normal per-token behavior is unchanged).
                static bool      s_last_ar_active  = false;
                static long long s_active_start_ms = 0;
                if (ar_active && !s_last_ar_active) {
                    s_active_start_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now().time_since_epoch()).count();
                }
                s_last_ar_active = ar_active;
                if (!hang && ar_active) {
                    const long long hb = g_ar_heartbeat_ms.load(std::memory_order_acquire);
                    if (hb > 0) {
                        const long long now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now().time_since_epoch()).count();
                        const long long baseline = (hb > s_active_start_ms) ? hb : s_active_start_ms;
                        hb_age_ms = now_ms - baseline;
                        if (hb_age_ms > g_ar_hb_budget_ms) {
                            hang = true;
                            hb_hang = true;
                            elapsed_ms = hb_age_ms;
                        }
                    }
                }
                if (hang) {
                    p->degraded = true;
                    char fire_detail[256];
                    if (hb_hang) {
                        snprintf(fire_detail, sizeof(fire_detail),
                                 "GLOBAL HANG -- per-token heartbeat stale %lldms > budget %lldms, "
                                 "stage=%s (NON-armed region: per-token D2H / blocking sync at "
                                 "wd_depth==0 = T27d-3 blind spot)",
                                 hb_age_ms, g_ar_hb_budget_ms,
                                 ggml_cuda_ar_stage_name(stage));
                        GGML_LOG_ERROR("%s: WDDM TDR WATCHDOG: %s. terminating to capture the "
                                       "exit code (GGML_CUDA_AR_HANG_EXIT=%d)\n",
                                       __func__, fire_detail, p->wd_hang_exit);
                    } else {
                        snprintf(fire_detail, sizeof(fire_detail),
                                 "AllReduce hang detected (main thread blocked in a CUDA region "
                                 "for %lldms > armed budget %lldms, stage=%s)",
                                 elapsed_ms, p->wd_budget_armed_ms,
                                 ggml_cuda_ar_stage_name(stage));
                        GGML_LOG_ERROR("%s: WDDM TDR WATCHDOG: %s. pipeline marked degraded "
                                       "(GGML_CUDA_AR_HANG_EXIT=%d)\n",
                                       __func__, fire_detail, p->wd_hang_exit);
                    }
                    // Flush BEFORE terminating: GGML_LOG is buffered and the
                    // redirect ( > log 2>&1 ) is block-buffered, so without this
                    // the message above is lost when TerminateProcess kills the
                    // process (T27d-4a: only a truncated timestamp survived).
                    // hang_terminate also persists fire_detail to a dedicated
                    // crash file (fflush+fclose) before TerminateProcess.
                    fflush(stdout);
                    fflush(stderr);
                    if (p->wd_hang_exit) {
                        ggml_cuda_ar_hang_terminate(p, "watchdog thread", elapsed_ms, fire_detail);
                    }
                    return;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
        });
    }

    // WARN (not INFO): the ggml-cuda INFO lines did not surface in the
    // user's console during the Option-A test; this banner must be visible
    // for acceptance.
    if (n_devices == 3) {
        GGML_LOG_WARN("%s: initialized sniper AllReduce pipeline (N=3, S4 Phase 1.5): 3 GPUs, "
                      "hub-and-spoke 2-round, F32 in / F32 wire / F32 out "
                      "(bit-exact stock butterfly order), %zu MB F32 chunked staging "
                      "x4 buffers (pool=%d), fused chunked launch, watchdog=%s "
                      "(host-side, budget=%dms, spin=%dns, fake_hang=%d, exit_on_hang=%d), "
                      "ingraph=%s\n",
                      __func__, p->buf3_bytes >> 20, GGML_CUDA_AR_POOL_SIZE,
                      (p->wd_budget_ms > 0) ? "on" : "off",
                      p->wd_budget_ms, p->wd_spin_ns, p->wd_fake_hang, p->wd_hang_exit,
                      p->ingraph_on ? "on (GGML_CUDA_AR_INGRAPH=1, decode ARs baked "
                                    "into captured graphs)" : "off");
    } else {
        GGML_LOG_WARN("%s: initialized sniper AllReduce pipeline: %zu GPUs, "
                      "F32 in / BF16 wire, %zu KB chunked kernel staging + %zu MB "
                      "copy-engine staging per GPU, "
                      "watchdog=%s (host-side, budget=%dms, spin=%dns, fake_hang=%d, exit_on_hang=%d)\n",
                      __func__, n_devices, p->buf_bytes >> 10, p->copy_bytes >> 20,
                      (p->wd_budget_ms > 0) ? "on" : "off",
                       p->wd_budget_ms, p->wd_spin_ns, p->wd_fake_hang, p->wd_hang_exit);
    }

    // Expose the pipeline to the outer watchdog scopes (ggml-cuda.cu) once
    // every field they may read is initialized.
    g_ar_wd_pipeline = p;

    return p;
}

void ggml_cuda_ar_pipeline_free(ggml_cuda_ar_pipeline * p) {
    if (!p) {
        return;
    }

    // Stop the host watchdog thread before touching its state.
    if (p->wd_thread.joinable()) {
        p->wd_stop = true;
        p->wd_thread.join();
    }
    // Clear the global before the rest of the teardown: outer scopes
    // (graph compute / stream sync) become no-ops from here on.
    g_ar_wd_pipeline = nullptr;

    // Drain all in-flight kernels before tearing down resources.
    for (int i = 0; i < p->n_devices; ++i) {
        if (p->streams[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaStreamSynchronize(p->streams[i]));
        }
    }

    for (int i = 0; i < p->n_devices; ++i) {
        p->host_buf[i].free();
        p->host_large[i].free();
        if (p->dev_tmp[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaFree(p->dev_tmp[i]));
        }
        ggml_cuda_set_device(p->devices[i]);
        for (int s = 0; s < GGML_CUDA_AR_POOL_SIZE; ++s) {
            if (p->ev_pool[i][s].app) { CUDA_CHECK(cudaEventDestroy(p->ev_pool[i][s].app)); }
            for (int c = 0; c < GGML_CUDA_AR_COPY_MAX_CHUNKS; ++c) {
                if (p->ev_pool[i][s].cpy[c]) { CUDA_CHECK(cudaEventDestroy(p->ev_pool[i][s].cpy[c])); }
            }
            if (p->ev_pool[i][s].h2d) { CUDA_CHECK(cudaEventDestroy(p->ev_pool[i][s].h2d)); }
            if (p->ev_pool[i][s].ker) { CUDA_CHECK(cudaEventDestroy(p->ev_pool[i][s].ker)); }
        }
        if (p->host_large_read_done[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaEventDestroy(p->host_large_read_done[i]));
        }
        if (p->dev_tmp_kernel_done[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaEventDestroy(p->dev_tmp_kernel_done[i]));
        }
        if (p->streams[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaStreamDestroy(p->streams[i]));
        }
    }
    p->arrival.free();
    p->arrival3.free();
    for (int g = 0; g < 4; ++g) {
        p->host3_decode[g].free();
    }
    // Round 7 (c): in-graph AR resources.
    if (p->ingraph_on) {
        for (size_t i = 0; i < p->ingraph_pos.size(); ++i) {
            for (int g = 0; g < 4; ++g) {
                p->ingraph_pos[i].slab[g].free();
            }
        }
        p->ingraph_pos.clear();
        p->gen_ctr.free();
        p->arrival_ingraph.free();
    }
    for (int i = 0; i < 3; ++i) {
        if (p->wd_ev3[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaEventDestroy(p->wd_ev3[i]));
        }
    }
    if (p->wd_ev) {
        CUDA_CHECK(cudaEventDestroy(p->wd_ev));
    }
    delete p;
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

// Asymmetric copy_impl (F32 tensor, BF16 wire, sniper): the local BF16
// scratch (src[i]; the caller already converted the F32 tensor into it on the
// compute stream) is streamed to pinned host memory over PCIe; the peer's
// BF16 is pulled into local device scratch (dev_tmp == src[i]) and
// accumulated in-place into the F32 tensor (dst[i]) via the float round-trip
// add kernel (bit-identical arithmetic to the upstream <float, nv_bfloat16>
// instantiation).
static bool ggml_cuda_ar_allreduce_copy_impl(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        nv_bfloat16 * const     src[GGML_CUDA_MAX_DEVICES],
        float * const           dst[GGML_CUDA_MAX_DEVICES],
        int64_t                 ne,
        size_t                  nbytes) {
    GGML_ASSERT(p->n_devices == 2);
    GGML_ASSERT(nbytes <= p->copy_bytes);
    GGML_ASSERT(ne <= std::numeric_limits<int>::max());

    const size_t chunk_bytes = GGML_AR_COPY_CHUNK;

    const int slot = ggml_cuda_ar_acquire_slot(p).slot;
    const size_t copy_chunks = (nbytes + chunk_bytes - 1) / chunk_bytes;
    GGML_ASSERT(copy_chunks <= GGML_CUDA_AR_COPY_MAX_CHUNKS);

    ggml_backend_cuda_context * cuda_ctx[2] = {};

    // Stage 1: both GPUs copy their local BF16 scratch to pinned host memory.
    for (int i = 0; i < 2; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        cuda_ctx[i] = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
        GGML_ASSERT(cuda_ctx[i]->device == p->devices[i]);

        ggml_cuda_ar_wait_for_compute(p, cuda_ctx[i], i, slot);

        // Wait for peer's H2D from our host_large[i] (recorded in the
        // previous AR's stage 2) to complete before we overwrite host_large[i].
        // host_large_read_done[peer] = peer finished reading host_large[i].
        // No-op on the first AR -- no prior record exists.
        if (p->host_large_read_done_valid) {
            const int peer = 1 - i;
            CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->host_large_read_done[peer]));
        }

        for (size_t c = 0; c < copy_chunks; ++c) {
            const size_t offset = c * chunk_bytes;
            const size_t this_bytes = (nbytes - offset) < chunk_bytes ?
                (nbytes - offset) : chunk_bytes;

            CUDA_CHECK(cudaMemcpyAsync(
                p->host_large[i].host + offset, reinterpret_cast<char *>(src[i]) + offset, this_bytes,
                cudaMemcpyDeviceToHost, p->streams[i]));
            CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].cpy[c], p->streams[i]));
        }
    }

    // Stage 2: each GPU waits for each peer D2H chunk, pulls that chunk back to
    // local device scratch (dev_tmp), then performs one device-local add over
    // the assembled peer tensor.  The H2Ds run on the AR stream (copy engine)
    // and the add_kernel runs on the caller's compute stream, so the AR stream
    // stays pure-copy and avoids an in-stream copy->compute engine switch every
    // AR.  dev_tmp is single-buffered: the AR stream waits cross-stream on the
    // prior AR's add_kernel-done event before overwriting it.
    for (int i = 0; i < 2; ++i) {
        const int peer = 1 - i;
        ggml_cuda_set_device(p->devices[i]);

        // Wait for the previous AR's add_kernel (on the compute stream) to
        // finish reading dev_tmp before our H2D overwrites it.  No-op on the
        // first copy_impl call.
        if (p->dev_tmp_kernel_done_valid) {
            CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->dev_tmp_kernel_done[i]));
        }

        for (size_t c = 0; c < copy_chunks; ++c) {
            const size_t offset = c * chunk_bytes;
            const size_t this_bytes = (nbytes - offset) < chunk_bytes ?
                (nbytes - offset) : chunk_bytes;

            CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->ev_pool[peer][slot].cpy[c]));
            CUDA_CHECK(cudaMemcpyAsync(
                p->dev_tmp[i] + offset, p->host_large[peer].host + offset, this_bytes,
                cudaMemcpyHostToDevice, p->streams[i]));
        }

        // Mark our reads of host_large[peer] complete so peer's next AR can
        // safely overwrite it.
        CUDA_CHECK(cudaEventRecord(p->host_large_read_done[i], p->streams[i]));

        // Hand off from AR stream (copy engine) to compute stream: compute
        // stream waits for all H2Ds to finish, then runs the add_kernel.
        CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].h2d, p->streams[i]));
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx[i]->stream(), p->ev_pool[i][slot].h2d));

        const int block_size = 256;
        int n_blocks = (int) ((ne + block_size - 1) / block_size);
        if (n_blocks > 1024) {
            n_blocks = 1024;
        }
        // dst[i] is the sliced F32 accumulator; the peer's BF16 was packed by
        // the H2Ds into dev_tmp from offset 0 (head-relative).
        ggml_cuda_ar_add_kernel_f32bf16<<<n_blocks, block_size, 0, cuda_ctx[i]->stream()>>>(
            dst[i],
            reinterpret_cast<const nv_bfloat16 *>(p->dev_tmp[i]),
            (int) ne);
        CUDA_CHECK(cudaGetLastError());

        // Record dev_tmp-released on the compute stream so the next copy_impl
        // can wait for the kernel to finish before overwriting dev_tmp.  Also
        // record AR-done as ev.ker for acquire_slot's pool-wraparound sync.
        CUDA_CHECK(cudaEventRecord(p->dev_tmp_kernel_done[i], cuda_ctx[i]->stream()));
        CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].ker, cuda_ctx[i]->stream()));
    }
    p->host_large_read_done_valid = true;
    p->dev_tmp_kernel_done_valid = true;

    return true;
}

// Outer-level chunker: copy_impl handles up to copy_bytes per call (limited by
// the host_large / dev_tmp allocation size).  When the full AR exceeds that,
// slice the tensor into copy_bytes-sized pieces and call copy_impl repeatedly.
// Each slice goes through its own stage 1 -> stage 2 cycle and acquires its own
// slot, so cross-AR fences and pool wraparound work the same way as for any
// other sequence of small ARs.
static bool ggml_cuda_ar_allreduce_copy_outer(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        nv_bfloat16 * const     src[GGML_CUDA_MAX_DEVICES],
        float * const           dst[GGML_CUDA_MAX_DEVICES],
        int64_t                 ne) {
    // Sniper: with the compile-time slab size, copy_bytes/WIRE_BYTES equals
    // GGML_AR_QWEN_UBATCH_MAX * GGML_AR_QWEN_HIDDEN, the largest AR this build
    // accepts -- so the loop below runs at most once in practice.
    const int64_t outer_max_elems = (int64_t) (p->copy_bytes / GGML_AR_WIRE_BYTES);
    GGML_ASSERT(outer_max_elems > 0);

    bool ok = true;
    for (int64_t outer_start = 0; outer_start < ne && ok; outer_start += outer_max_elems) {
        const int64_t outer_ne     = std::min(outer_max_elems, ne - outer_start);
        const size_t  outer_nbytes = (size_t) outer_ne * GGML_AR_WIRE_BYTES;

        nv_bfloat16 * src_slice[GGML_CUDA_MAX_DEVICES] = {};
        float *       dst_slice[GGML_CUDA_MAX_DEVICES] = {};
        for (int i = 0; i < p->n_devices; ++i) {
            src_slice[i] = src[i] + outer_start;
            dst_slice[i] = dst[i] + outer_start;
        }
        ok = ggml_cuda_ar_allreduce_copy_impl(
            p, backends, src_slice, dst_slice, outer_ne, outer_nbytes);
    }
    return ok;
}

// ---------------------------------------------------------------------------
// Optional per-AR cost tracing (GGML_CUDA_AR3_TRACE=1, diagnostic only):
// localizes where the per-AR critical-path time lives:
//   host_us  = host-side dispatch time of the whole AR (3 set_device +
//              launches + event records), steady_clock.
//   ker_us[r] = per-rank wall time between a start event (recorded right
//              before the launch) and an end event (recorded right after,
//              same stream point as ev.ker) = queue wait + kernel execution.
// Events are read POOL_SIZE ARs later -- just BEFORE the new AR's rank loop
// re-records the same event handles (a read after the launches would hit
// the new AR's own incomplete end events: cudaEventElapsedTime returns
// cudaErrorNotReady and 0 us).  By that point the pool-wraparound fences
// (in acquire_slot, all ranks) have completed the old AR's kernels, so the
// reads add no synchronization.  One summary line per 64 ARs.
// ---------------------------------------------------------------------------
struct ggml_cuda_ar3_trace_slot {
    double      host_us = 0.0;
    cudaEvent_t ev[3][2] = {}; // [rank][start, end]
};
static ggml_cuda_ar3_trace_slot g_ar3_trace_ring[GGML_CUDA_AR_POOL_SIZE];
static bool   g_ar3_trace_inited = false;
static bool   g_ar3_trace_on     = false;
static int    g_ar3_trace_total  = 0; // ARs dispatched since trace start
static int    g_ar3_trace_win_n  = 0; // samples in the current window
static double g_ar3_trace_host   = 0.0;
static double g_ar3_trace_ker[3] = {0.0, 0.0, 0.0};
static bool   g_ar3_trace_elapsed_warned = false;

static bool ggml_cuda_ar3_trace_active(const ggml_cuda_ar_pipeline * p) {
    if (!g_ar3_trace_inited) {
        g_ar3_trace_inited = true;
        const char * env = getenv("GGML_CUDA_AR3_TRACE");
        g_ar3_trace_on = (env != nullptr && atoi(env) == 1);
        if (g_ar3_trace_on) {
            // Events are context-specific here: create each rank's events
            // with that rank's device current (same pattern as the ev_pool
            // init in ggml_cuda_ar_pipeline_init).
            for (int r = 0; r < 3 && g_ar3_trace_on; ++r) {
                ggml_cuda_set_device(p->devices[r]);
                for (int s = 0; s < GGML_CUDA_AR_POOL_SIZE && g_ar3_trace_on; ++s) {
                    for (int k = 0; k < 2 && g_ar3_trace_on; ++k) {
                        if (cudaEventCreate(&g_ar3_trace_ring[s].ev[r][k]) != cudaSuccess) {
                            g_ar3_trace_on = false; // tracing is best-effort
                        }
                    }
                }
            }
            if (g_ar3_trace_on) {
                GGML_LOG_WARN("%s: [trace] GGML_CUDA_AR3_TRACE=1: per-AR cost tracing ON (summary every 64 ARs)\n",
                              __func__);
            }
        }
    }
    return g_ar3_trace_on;
}

// N=3 (S4 Phase 1, fused chunked launch since Phase 1.5b):
// hub-and-spoke 2-round, F32 wire for all sizes.
// The whole AR is ONE kernel launch per rank: grid =
// GGML_AR_BLOCKS x n_chunks (chunks at buf3_bytes / 4 B elements each).
// Every (chunk, block) stripe owns its own staging slot (slots[c]), token
// (tokens[c]) and arrival group block, so the chunks run concurrently and
// the in-kernel protocol is unchanged.  All slots of the AR are acquired up
// front (same token sequence and pool-wraparound fences as the old per-chunk
// loop); the single launch covers them all, so ev.ker -- acquire_slot's
// pool-wraparound sync -- is recorded on every slot at that one stream point.
// Same-stream ordering subsumes any cross-stream handshake (AR is a barrier
// here).  Returns true once all launches are enqueued.
// S4 Phase 2 (opt-in): BF16-wire N=3 hub-and-spoke variant (kernel below);
// called from ggml_cuda_ar_allreduce_3r for prefill-sized ARs only.
static bool ggml_cuda_ar_allreduce_3r_bf16(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        ggml_tensor           ** tensors,
        int64_t                 ne,
        bool *                  compute_flag);

static bool ggml_cuda_ar_allreduce_3r(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        ggml_tensor           ** tensors,
        int64_t                 ne,
        bool *                  compute_flag) {

    // S4 Phase 2 (opt-in): route prefill-sized ARs to the BF16-wire variant
    // (halves the PCIe bytes on the latency-dominant prefill AR).  Decode
    // (small ne) stays on the F32 path below.
    if (p->bf16_prefill &&
        (size_t) ne * GGML_AR_ELEM_BYTES >= GGML_AR3_BF16_PREFILL_MIN_BYTES) {
        return ggml_cuda_ar_allreduce_3r_bf16(p, backends, tensors, ne, compute_flag);
    }

    const size_t max_chunk_elems = p->buf3_bytes / GGML_AR_ELEM_BYTES;
    GGML_ASSERT(max_chunk_elems % 4 == 0); // F32 vector width

    const int n_chunks = (int) ((ne + (int64_t) max_chunk_elems - 1) / (int64_t) max_chunk_elems);
    GGML_ASSERT(n_chunks >= 1 && n_chunks <= GGML_AR3_MAX_CHUNKS);

    // Per-AR cost trace (GGML_CUDA_AR3_TRACE=1): ring slot for this AR.  The
    // entry it overwrites belongs to the AR dispatched POOL_SIZE ARs ago,
    // whose kernels are complete (see the fence argument at the trace state).
    const bool tr       = ggml_cuda_ar3_trace_active(p);
    const int  tr_idx   = tr ? (g_ar3_trace_total % GGML_CUDA_AR_POOL_SIZE) : 0;
    auto       tr_t0    = std::chrono::steady_clock::now();

    // Acquire every chunk's slot up front: the token sequence and the
    // pool-wraparound fences are identical to the old per-chunk launch loop,
    // but the launches themselves fuse into one kernel per rank.
    int slots[GGML_AR3_MAX_CHUNKS] = {};
    ggml_cuda_ar3_chunk_params cp  = {};
    for (int c = 0; c < n_chunks; ++c) {
        const auto [slot, token] = ggml_cuda_ar_acquire_slot(p);
        slots[c]     = slot;
        cp.tokens[c] = token;
    }

    // Per-slot strides relative to slot slots[0] (the base pointers below
    // point at slot 0): elements for the F32 staging buffers, ints for the
    // 4-group arrival block.  Carried to the kernel BY VALUE in cp -- a
    // fixed-size array param decays to a pointer in a __global__ signature
    // (see ggml_cuda_ar3_chunk_params), so the struct is the only safe form.
    const int buf3_elems      = (int) (p->buf3_bytes / GGML_AR_ELEM_BYTES);
    const int arr_slot_stride = 4 * GGML_CUDA_AR_KERNEL_BLOCKS *
                                (int) (GGML_CUDA_AR_ARRIVAL_STRIDE / sizeof(int));
    for (int c = 0; c < n_chunks; ++c) {
        cp.host_off[c] = (slots[c] - slots[0]) * buf3_elems;
        cp.arr_off[c]  = (slots[c] - slots[0]) * arr_slot_stride;
    }

    // Read the POOL_SIZE-AR-old ring slot NOW: the rank loop below will
    // re-record the same event handles for this AR, and reading after the
    // launches would measure this AR's own incomplete end events (NotReady
    // -> 0 us).  The old AR's kernels are complete -- the pool-wraparound
    // fences in acquire_slot above synced every rank.  Each rank's events
    // are queried with that rank's device current (context-specific here).
    if (tr && g_ar3_trace_total >= GGML_CUDA_AR_POOL_SIZE) {
        const auto & old = g_ar3_trace_ring[tr_idx];
        float ms[3] = {0.0f, 0.0f, 0.0f};
        for (int r = 0; r < 3; ++r) {
            ggml_cuda_set_device(p->devices[r]);
            const cudaError_t e =
                cudaEventElapsedTime(&ms[r], old.ev[r][0], old.ev[r][1]);
            if (e != cudaSuccess && !g_ar3_trace_elapsed_warned) {
                g_ar3_trace_elapsed_warned = true;
                GGML_LOG_WARN("%s: [trace] cudaEventElapsedTime r%d = %s "
                              "(ker values may be 0)\n",
                              __func__, r, cudaGetErrorString(e));
            }
        }
        g_ar3_trace_host += old.host_us;
        for (int r = 0; r < 3; ++r) {
            g_ar3_trace_ker[r] += ms[r] * 1000.0;
        }
        ++g_ar3_trace_win_n;
        if (g_ar3_trace_win_n >= 64) {
            GGML_LOG_WARN(
                "%s: [trace] AR#%-6d n=%d host avg %8.1f us | ker avg "
                "r0 %8.1f / r1 %8.1f / r2 %8.1f us\n",
                __func__, g_ar3_trace_total - g_ar3_trace_win_n,
                g_ar3_trace_win_n,
                g_ar3_trace_host / g_ar3_trace_win_n,
                g_ar3_trace_ker[0] / g_ar3_trace_win_n,
                g_ar3_trace_ker[1] / g_ar3_trace_win_n,
                g_ar3_trace_ker[2] / g_ar3_trace_win_n);
            g_ar3_trace_host = 0.0;
            g_ar3_trace_ker[0] = g_ar3_trace_ker[1] = g_ar3_trace_ker[2] = 0.0;
            g_ar3_trace_win_n = 0;
        }
    }

    const size_t base0 = (size_t) slots[0] * p->buf3_bytes;

    for (int i = 0; i < 3; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
        GGML_ASSERT(cuda_ctx->device == p->devices[i]);
        cudaStream_t stream = cuda_ctx->stream();

        float * data = static_cast<float *>(tensors[i]->data);

        // Match NCCL/meta-backend semantics: inactive shards
        // contribute zeros (F32 input).
        if (!compute_flag[i]) {
            CUDA_CHECK(cudaMemsetAsync(data, 0, (size_t) ne * GGML_AR_ELEM_BYTES, stream));
        }

        // Host buffer roles per rank:
        //   R0 (hub): reads host3_decode[0] (R1) + [1] (R2);
        //             writes [2] (acc0) + [3] (final).
        //   R1: writes [0], reads [2].  R2: writes [1], reads [3].
        float * const h0 = reinterpret_cast<float *>(p->host3_decode[0].dev + base0);
        float * const h1 = reinterpret_cast<float *>(p->host3_decode[1].dev + base0);
        float * const hA = reinterpret_cast<float *>(p->host3_decode[2].dev + base0);
        float * const hF = reinterpret_cast<float *>(p->host3_decode[3].dev + base0);

        float       * host_self  = (i == 1) ? h0 : (i == 2) ? h1 : nullptr;
        const float * host_p1    = (i == 0) ? h0 : nullptr;
        const float * host_p2    = (i == 0) ? h1 : nullptr;
        float       * host_out_a = (i == 0) ? hA : nullptr;
        float       * host_out_f = (i == 0) ? hF : nullptr;
        const float * host_in_a  = (i == 1) ? hA : nullptr;
        const float * host_in_f  = (i == 2) ? hF : nullptr;

        int * arr_base = reinterpret_cast<int *>(p->arrival3.dev) +
                         (size_t) slots[0] * arr_slot_stride;

        dim3 grid(GGML_AR_BLOCKS * n_chunks);
        if (tr) {
            CUDA_CHECK(cudaEventRecord(g_ar3_trace_ring[tr_idx].ev[i][0], stream));
        }
        ggml_cuda_ar_kernel_3r_f32<<<grid, dim3(GGML_AR_THREADS), 0, stream>>>(
            data, data,
            host_self,
            host_p1, host_p2,
            host_out_a, host_out_f,
            host_in_a, host_in_f,
            static_cast<int>(ne),
            static_cast<int>(max_chunk_elems),
            n_chunks,
            i,
            arr_base,
            cp,
            p->wd_spin_ns,
            p->wd_fake_hang);

        CUDA_CHECK(cudaGetLastError());

        // One launch covers all of this AR's slots; they complete at the
        // same stream point, so record the pool fence event on every slot.
        // acquire_slot's pool-wraparound sync then waits for this whole AR
        // before any rank reuses one of the slots -- strictly stronger than
        // the old per-chunk record, and deadlock-free for the same reason.
        for (int c = 0; c < n_chunks; ++c) {
            CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slots[c]].ker, stream));
        }
        if (tr) {
            CUDA_CHECK(cudaEventRecord(g_ar3_trace_ring[tr_idx].ev[i][1], stream));
        }
    }
    if (tr) {
        auto tr_t1 = std::chrono::steady_clock::now();
        const double host_us =
            std::chrono::duration<double, std::micro>(tr_t1 - tr_t0).count();
        g_ar3_trace_ring[tr_idx].host_us = host_us;
        ++g_ar3_trace_total;
    }
    return true;
}

// S4 Phase 2 (opt-in): host-side driver for the BF16-wire N=3 prefill path.
// Mirrors ggml_cuda_ar_allreduce_3r (same slot acquisition, same role
// mapping, same pool fences) but the staging buffers are interpreted as BF16
// and the wire is half the bytes.  No per-AR trace (the A/B is measured via
// prefill t/s, not per-AR cost); the F32 path keeps the trace.
static bool ggml_cuda_ar_allreduce_3r_bf16(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        ggml_tensor           ** tensors,
        int64_t                 ne,
        bool *                  compute_flag) {

    // Same chunking as the F32 path (max_chunk_elems F32-equivalent elements);
    // the BF16 wire uses half the bytes, so each chunk comfortably fits its
    // buf3_bytes slot.
    const size_t max_chunk_elems = p->buf3_bytes / GGML_AR_ELEM_BYTES;
    GGML_ASSERT(max_chunk_elems % 4 == 0);

    const int n_chunks = (int) ((ne + (int64_t) max_chunk_elems - 1) / (int64_t) max_chunk_elems);
    GGML_ASSERT(n_chunks >= 1 && n_chunks <= GGML_AR3_MAX_CHUNKS);

    int slots[GGML_AR3_MAX_CHUNKS] = {};
    ggml_cuda_ar3_chunk_params cp  = {};
    for (int c = 0; c < n_chunks; ++c) {
        const auto [slot, token] = ggml_cuda_ar_acquire_slot(p);
        slots[c]     = slot;
        cp.tokens[c] = token;
    }

    // BF16 slot stride: buf3_bytes holds buf3_bytes/2 BF16 elements (vs
    // buf3_bytes/4 F32).  The per-slot byte offset is unchanged (buf3_bytes).
    const int buf3_elems_bf16 = (int) (p->buf3_bytes / GGML_AR_WIRE_BYTES);
    const int arr_slot_stride = 4 * GGML_CUDA_AR_KERNEL_BLOCKS *
                                (int) (GGML_CUDA_AR_ARRIVAL_STRIDE / sizeof(int));
    for (int c = 0; c < n_chunks; ++c) {
        cp.host_off[c] = (slots[c] - slots[0]) * buf3_elems_bf16;
        cp.arr_off[c]  = (slots[c] - slots[0]) * arr_slot_stride;
    }

    const size_t base0 = (size_t) slots[0] * p->buf3_bytes;

    for (int i = 0; i < 3; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
        GGML_ASSERT(cuda_ctx->device == p->devices[i]);
        cudaStream_t stream = cuda_ctx->stream();

        float * data = static_cast<float *>(tensors[i]->data);

        // Inactive shards contribute zeros (F32 input), same as the F32 path.
        if (!compute_flag[i]) {
            CUDA_CHECK(cudaMemsetAsync(data, 0, (size_t) ne * GGML_AR_ELEM_BYTES, stream));
        }

        // Host buffer roles per rank (identical to the F32 path), interpreted
        // as the BF16 wire:
        //   R0 (hub): reads host3_decode[0] (R1) + [1] (R2);
        //             writes [2] (acc0) + [3] (final).
        //   R1: writes [0], reads [2].  R2: writes [1], reads [3].
        nv_bfloat16 * const h0 = reinterpret_cast<nv_bfloat16 *>(p->host3_decode[0].dev + base0);
        nv_bfloat16 * const h1 = reinterpret_cast<nv_bfloat16 *>(p->host3_decode[1].dev + base0);
        nv_bfloat16 * const hA = reinterpret_cast<nv_bfloat16 *>(p->host3_decode[2].dev + base0);
        nv_bfloat16 * const hF = reinterpret_cast<nv_bfloat16 *>(p->host3_decode[3].dev + base0);

        nv_bfloat16       * host_self  = (i == 1) ? h0 : (i == 2) ? h1 : nullptr;
        const nv_bfloat16 * host_p1    = (i == 0) ? h0 : nullptr;
        const nv_bfloat16 * host_p2    = (i == 0) ? h1 : nullptr;
        nv_bfloat16       * host_out_a = (i == 0) ? hA : nullptr;
        nv_bfloat16       * host_out_f = (i == 0) ? hF : nullptr;
        const nv_bfloat16 * host_in_a  = (i == 1) ? hA : nullptr;
        const nv_bfloat16 * host_in_f  = (i == 2) ? hF : nullptr;

        int * arr_base = reinterpret_cast<int *>(p->arrival3.dev) +
                         (size_t) slots[0] * arr_slot_stride;

        dim3 grid(GGML_AR_BLOCKS * n_chunks);
        ggml_cuda_ar_kernel_3r_f32bf16<<<grid, dim3(GGML_AR_THREADS), 0, stream>>>(
            data, data,
            host_self,
            host_p1, host_p2,
            host_out_a, host_out_f,
            host_in_a, host_in_f,
            static_cast<int>(ne),
            static_cast<int>(max_chunk_elems),
            n_chunks,
            i,
            arr_base,
            cp,
            p->wd_spin_ns,
            p->wd_fake_hang);

        CUDA_CHECK(cudaGetLastError());

        // One launch covers all of this AR's slots; record the pool fence
        // event on every slot (same as the F32 path).
        for (int c = 0; c < n_chunks; ++c) {
            CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slots[c]].ker, stream));
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Round 7 (c): in-graph AR -- position table, no-op gate helpers, capture
// append.  The no-op gate itself lives in ggml_cuda_ar_allreduce (below);
// the capture append and the per-rank mode setter are called from
// ggml-cuda.cu.
// ---------------------------------------------------------------------------

// v0.8 (b): position lookup by STABLE identity = (this rank's subgraph cgraph
// pointer, ne).  The cgraph pointer (ggml_cuda_ar_ingraph_pos::cgraph_id[rank])
// is invariant across re-captures (unlike the volatile tensor pointer the v0.6
// (ptr, ne, rank) key used), but the SAME ggml_cgraph object is captured for
// several batch sizes (T26a: ne in {5120,10240,20480}); keying on cgraph alone
// let a re-capture at a different ne reuse the wrong position, whose append
// then skipped the bake (shape mismatch) while the ne-blind gate still no-oped
// -> the AR was never reduced -> garbage decode.  Adding ne to the key gives
// each (cgraph, ne) its own position + baked kernel.  Linear scan over the
// (bounded) position table -- npos is at most n_subgraphs x (distinct ne per
// subgraph), and this runs ~3x per AR on the host gate.
static int ggml_cuda_ar_ingraph_lookup_by_cgraph_ne(const ggml_cuda_ar_pipeline * p,
                                                    int rank, const void * cgraph_id,
                                                    int64_t ne) {
    if (cgraph_id == nullptr) {
        return -1;
    }
    for (size_t i = 0; i < p->ingraph_pos.size(); ++i) {
        if (p->ingraph_pos[i].cgraph_id[rank] == cgraph_id &&
            p->ingraph_pos[i].ne == ne) {
            return (int) i;
        }
    }
    return -1;
}

// Assign (or keep) the position for this AR's tensor set.  Allocates the
// position's dedicated staging slab lazily.  Returns the position, or -1
// when the position budget is exhausted or allocation failed (allocation
// failure disables in-graph process-wide; everything stays host-eager).
static int ggml_cuda_ar_ingraph_register(ggml_cuda_ar_pipeline * p,
                                         const ggml_tensor * const * tensors,
                                         int64_t ne) {
    // v0.7 (a): identity = the per-rank STABLE cgraph pointers (published by
    // set_mode into p->ingraph_cgraph_id).  All three ranks of one subgraph
    // share one position; a re-capture keeps the cgraph_id, so the same
    // position is reused and only the volatile data pointers are refreshed.
    int pos = -1;
    for (int r = 0; r < 3; ++r) {
        const int have = ggml_cuda_ar_ingraph_lookup_by_cgraph_ne(p, r,
                                                                  p->ingraph_cgraph_id[r],
                                                                  ne);
        if (have < 0) {
            pos = -1; // at least one rank is new -> new position set
            break;
        }
        if (pos < 0) {
            pos = have;
        } else if (have != pos) {
            pos = -1; // inconsistent (should not happen) -> new position set
            break;
        }
    }
    if (pos >= 0) {
        // Reuse the existing position (re-capture): refresh the volatile
        // per-rank data pointers only.
        for (int r = 0; r < 3; ++r) {
            p->ingraph_pos[pos].data[r] = static_cast<const float *>(tensors[r]->data);
        }
        return pos;
    }
    // No shared position yet: create a new one (if the budget allows).
    if ((int) p->ingraph_pos.size() >= GGML_CUDA_AR_INGRAPH_MAX_POS) {
        if (!p->ingraph_exhausted_logged) {
            p->ingraph_exhausted_logged = true;
            GGML_LOG_ERROR("%s: in-graph AR position budget exhausted (%d); "
                           "further decode ARs stay host-eager\n",
                           __func__, GGML_CUDA_AR_INGRAPH_MAX_POS);
        }
        return -1;
    }
    pos = (int) p->ingraph_pos.size();
    ggml_cuda_ar_ingraph_pos e;
    e.ne = ne;
    for (int r = 0; r < 3; ++r) {
        e.data[r]      = static_cast<const float *>(tensors[r]->data);
        e.cgraph_id[r] = p->ingraph_cgraph_id[r];
    }
    for (int g = 0; g < 4; ++g) {
        if (e.slab[g].alloc(GGML_AR3_INGRAPH_BUF_BYTES) != cudaSuccess) {
            GGML_LOG_ERROR("%s: in-graph slab alloc failed (pos %d, buffer %d, "
                           "%zu bytes); disabling in-graph AR process-wide\n",
                           __func__, pos, g, GGML_AR3_INGRAPH_BUF_BYTES);
            for (int f = 0; f < g; ++f) {
                e.slab[f].free();
            }
            p->ingraph_on = false;
            return -1;
        }
    }
    p->ingraph_pos.push_back(std::move(e));
    return pos;
}

// Per-rank incremental registration: register a single (rank, data) entry,
// joining an existing same-ne position that does not yet contain this rank
// (and has < 3 ranks) or creating a new one.  Called from
// ggml_cuda_ar_ingraph_append BEFORE the append, so the position is
// guaranteed to exist by the time the AR kernel is baked into the capturing
// graph.  The per-GPU appends (one per rank, in order) run before the
// meta-level gate, so all three ranks of one AR are registered (and baked)
// before the gate's no-op check.  The full ggml_cuda_ar_ingraph_register
// (gate) remains for the host-eager path; the two are consistent (a
// position created here is seen as fully-registered by the gate, and a
// position created by the gate is seen as registered by a later append).
// Returns the position, or -1 when the position budget is exhausted or the
// slab allocation failed (allocation failure disables in-graph process-wide;
// everything stays host-eager).
static int ggml_cuda_ar_ingraph_register_rank(ggml_cuda_ar_pipeline * p,
                                              int rank, const float * data,
                                              int64_t ne, const void * cgraph_id) {
    // v0.7 (a) -- THE re-capture fix: this rank's cgraph pointer is the STABLE
    // position identity.  If it was already registered by an earlier capture of
    // the same subgraph, REUSE that position and only update the volatile data
    // pointer.  Without this, a re-capture (new data ptr) missed the old
    // position, joined/created a NEW one, and grew the table unboundedly while
    // desyncing the per-position gen_ctr/arrival rings (T25a-2 root cause).
    const int have_c = ggml_cuda_ar_ingraph_lookup_by_cgraph_ne(p, rank, cgraph_id, ne);
    if (have_c >= 0) {
        p->ingraph_pos[have_c].data[rank] = data; // volatile ptr refreshed
        return have_c;
    }
    // First capture for this (rank, cgraph_id): join an existing same-ne
    // position that does not yet contain this rank (and has < 3 ranks), or
    // create a new one.  The three ranks of one subgraph are appended
    // back-to-back (rank 0 -> 1 -> 2), so rank 1/2 join the position rank 0
    // just created.
    for (size_t i = 0; i < p->ingraph_pos.size(); ++i) {
        ggml_cuda_ar_ingraph_pos & e = p->ingraph_pos[i];
        if (e.ne != ne || e.data[rank] != nullptr) {
            continue;
        }
        int n_ranks = 0;
        for (int r = 0; r < 3; ++r) {
            if (e.data[r] != nullptr) {
                ++n_ranks;
            }
        }
        if (n_ranks >= 3) {
            continue;
        }
        e.data[rank]      = data;
        e.cgraph_id[rank] = cgraph_id;
        return (int) i;
    }
    // No joinable position: create a new one (if the budget allows).
    if ((int) p->ingraph_pos.size() >= GGML_CUDA_AR_INGRAPH_MAX_POS) {
        if (!p->ingraph_exhausted_logged) {
            p->ingraph_exhausted_logged = true;
            GGML_LOG_ERROR("%s: in-graph AR position budget exhausted (%d); "
                           "further decode ARs stay host-eager\n",
                           __func__, GGML_CUDA_AR_INGRAPH_MAX_POS);
        }
        return -1;
    }
    const int pos = (int) p->ingraph_pos.size();
    ggml_cuda_ar_ingraph_pos e;
    e.ne = ne;
    e.data[rank]      = data;
    e.cgraph_id[rank] = cgraph_id;
    for (int g = 0; g < 4; ++g) {
        if (e.slab[g].alloc(GGML_AR3_INGRAPH_BUF_BYTES) != cudaSuccess) {
            GGML_LOG_ERROR("%s: in-graph slab alloc failed (pos %d, buffer %d, "
                           "%zu bytes); disabling in-graph AR process-wide\n",
                           __func__, pos, g, GGML_AR3_INGRAPH_BUF_BYTES);
            for (int f = 0; f < g; ++f) {
                e.slab[f].free();
            }
            p->ingraph_on = false;
            return -1;
        }
    }
    p->ingraph_pos.push_back(std::move(e));
    return pos;
}

// Round 7 (c): append this rank's in-graph AR kernel to the capturing
// stream.  Called from ggml-cuda.cu at the end of a graph capture, after
// the subgraph's compute nodes and before the final chunk's EndCapture, so
// the kernel is baked into the captured graph (and executes once during
// the capture pass's launch).  data/ne are this rank's AR tensor (the
// subgraph cgraph's last node).  Registers this rank's position first
// (per-rank incremental; the meta-level gate runs after these appends, so
// registering here is what makes the position exist by bake time), then
// bakes the kernel.  No-op unless in-graph is enabled and the size is
// decode-sized (prefill ARs stay host-eager on the pool path).
void ggml_cuda_ar_ingraph_append(ggml_backend_cuda_context * cuda_ctx,
                                 const float * data, int64_t ne,
                                 const void * cgraph_id) {
    ggml_cuda_ar_pipeline * p = g_ar_wd_pipeline;
    if (p == nullptr || !p->ingraph_on || p->n_devices != 3) {
        return;
    }
    if (data == nullptr || ne <= 0 || ne > GGML_AR3_INGRAPH_MAX_NE) {
        return;
    }
    int rank = -1;
    for (int i = 0; i < 3; ++i) {
        if (p->devices[i] == cuda_ctx->device) {
            rank = i;
            break;
        }
    }
    if (rank < 0) {
        return;
    }
    // Register this rank's position first (per-rank incremental), so the
    // position is guaranteed to exist by the time the AR kernel is baked
    // into the capturing graph.  The per-GPU appends run before the
    // meta-level gate, so the gate later sees the position registered and
    // no-ops (the baked in-graph AR kernel performs the reduction).
    const int pos = ggml_cuda_ar_ingraph_register_rank(p, rank, data, ne,
                                                       cgraph_id);
    if (pos < 0) {
        // Position budget exhausted or slab allocation failed (in-graph
        // disabled process-wide); this AR stays host-eager.
        return;
    }
    // Safety net (unreachable since v0.4: the position key includes ne, so
    // register_rank can only return a same-ne position).  If it ever fires,
    // skipping the bake is safe: the gate looks up the same (rank, ptr, ne)
    // key, finds no baked position, and runs this AR host-eager.
    if (p->ingraph_pos[pos].ne != ne) {
        static bool ingraph_shape_mismatch_logged = false;
        if (!ingraph_shape_mismatch_logged) {
            ingraph_shape_mismatch_logged = true;
            GGML_LOG_ERROR("%s: in-graph shape mismatch (registered ne=%lld, "
                           "got %lld); this AR stays host-eager\n",
                           __func__, (long long) p->ingraph_pos[pos].ne,
                           (long long) ne);
        }
        return;
    }

    static bool ingraph_capture_logged = false;
    if (!ingraph_capture_logged) {
        ingraph_capture_logged = true;
        GGML_LOG_WARN("%s: [ingraph] baking decode AR into captured graphs "
                      "(first pos=%d, ne=%lld, slab=%zu KB x4; host AR dispatch "
                      "off for baked ARs; GGML_CUDA_AR3_TRACE now covers "
                      "host-eager ARs only)\n",
                      __func__, pos, (long long) ne,
                      GGML_AR3_INGRAPH_BUF_BYTES >> 10);
    }

    cudaStream_t stream = cuda_ctx->stream();
    float *      dst    = const_cast<float *>(data);

    // Staging roles per rank (same convention as the 3-rank dispatch):
    //   R0 (hub): reads slab[0] (R1) + slab[1] (R2); writes slab[2] (acc0)
    //             + slab[3] (final).  R1: writes [0], reads [2].
    //   R2: writes [1], reads [3].
    float * h0 = reinterpret_cast<float *>(p->ingraph_pos[pos].slab[0].dev);
    float * h1 = reinterpret_cast<float *>(p->ingraph_pos[pos].slab[1].dev);
    float * hA = reinterpret_cast<float *>(p->ingraph_pos[pos].slab[2].dev);
    float * hF = reinterpret_cast<float *>(p->ingraph_pos[pos].slab[3].dev);

    int * arr_base = reinterpret_cast<int *>(p->arrival_ingraph.dev) +
                     (size_t) pos * 4 * GGML_CUDA_AR_KERNEL_BLOCKS *
                     (int) (GGML_CUDA_AR_ARRIVAL_STRIDE / sizeof(int));
    unsigned int * gctr = reinterpret_cast<unsigned int *>(p->gen_ctr.dev) +
                          (size_t) pos * 3 * GGML_CUDA_AR_KERNEL_BLOCKS +
                          (size_t) rank * GGML_CUDA_AR_KERNEL_BLOCKS;

    ggml_cuda_ar_kernel_3r_ingraph_f32<<<dim3(GGML_CUDA_AR_KERNEL_BLOCKS),
                                         dim3(GGML_AR_THREADS), 0, stream>>>(
        data, dst,
        (rank == 1) ? h0 : (rank == 2) ? h1 : nullptr,
        (rank == 0) ? h0 : nullptr,
        (rank == 0) ? h1 : nullptr,
        (rank == 0) ? hA : nullptr,
        (rank == 0) ? hF : nullptr,
        (rank == 1) ? hA : nullptr,
        (rank == 2) ? hF : nullptr,
        static_cast<int>(ne),
        rank,
        arr_base,
        gctr,
        p->wd_spin_ns,
        p->wd_fake_hang);
    CUDA_CHECK(cudaGetLastError());
}

// Round 7 (c): per-rank mode for the in-graph no-op gate: 0 = DIRECT
// (host-eager AR), 1 = CAPTURE, 2 = REPLAY.  Called from
// ggml_backend_cuda_graph_compute before each subgraph compute.
void ggml_cuda_ar_ingraph_set_mode(int device, int mode, const void * cgraph_id) {
    ggml_cuda_ar_pipeline * p = g_ar_wd_pipeline;
    if (p == nullptr || p->n_devices != 3) {
        return;
    }
    for (int i = 0; i < 3; ++i) {
        if (p->devices[i] == device) {
            p->ingraph_mode[i] = mode;
            p->ingraph_cgraph_id[i] = cgraph_id; // v0.7 (a): stable position id
            return;
        }
    }
}

// T25a-1: in-graph VERIFY canary dump.  Reads the host-mapped gen_ctr and
// arrival_ingraph state directly (mapped pinned host memory -- NO GPU calls)
// and logs a compact summary (max/min token) plus the first positions'
// gen_ctr words.  Called from the in-graph gate on an idle->resume
// transition (S0) and at +1s/+2s (S1/S2); comparing S0/S1/S2 tells whether
// gen_ctr is advancing (mapping intact), frozen (stale baked device pointer),
// or reset (token desync).
// v0.6: session budget for VERIFY canary dumps (raised from the v0.5 hardcap of
// 6 so the canary keeps covering a long 24h run).  Each idle->resume emits up to
// 3 (S0/S1/S2) and each graph eviction emits 1.  100000 is far above any
// realistic 24h dump count.
constexpr int GGML_CUDA_AR_VERIFY_DUMP_CAP = 100000;

static void ggml_cuda_ar_ingraph_verify_dump(ggml_cuda_ar_pipeline * p,
                                             const char * tag,
                                             double gap_s, int64_t ne) {
    if (p->gen_ctr.host == nullptr || p->arrival_ingraph.host == nullptr) {
        return;
    }
    const int npos = (int) std::min<size_t>((size_t) 8, p->ingraph_pos.size());
    if (npos <= 0) {
        GGML_LOG_WARN("%s: [ingraph-verify] %s: gap=%.2fs ne=%lld positions=0 "
                      "(nothing to dump)\n",
                      __func__, tag, gap_s, (long long) ne);
        return;
    }
    const unsigned int * gc  = reinterpret_cast<const unsigned int *>(p->gen_ctr.host);
    const int *          arr = reinterpret_cast<const int *>(p->arrival_ingraph.host);
    constexpr int BLOCKS   = GGML_CUDA_AR_KERNEL_BLOCKS;                       // 8
    constexpr int STRIDE_I = (int) (GGML_CUDA_AR_ARRIVAL_STRIDE / sizeof(int)); // 16
    // gen_ctr layout:  [pos][rank 0..2][block 0..7]         -> 24 u32 / pos
    // arrival layout:  [pos][group 0..3][block 0..7][0..15] -> 512 ints / pos
    unsigned int gc_max = 0;
    unsigned int gc_min = std::numeric_limits<unsigned int>::max();
    int          ar_max = 0;
    for (int pos = 0; pos < npos; ++pos) {
        for (int r = 0; r < 3; ++r) {
            for (int b = 0; b < BLOCKS; ++b) {
                const unsigned int v = gc[(size_t) pos * 3 * BLOCKS +
                                          (size_t) r * BLOCKS + (size_t) b];
                if (v > gc_max) { gc_max = v; }
                if (v < gc_min) { gc_min = v; }
            }
        }
        for (int g = 0; g < 4; ++g) {
            for (int b = 0; b < BLOCKS; ++b) {
                for (int k = 0; k < STRIDE_I; ++k) {
                    const int v = arr[(size_t) pos * 4 * BLOCKS * STRIDE_I +
                                      (size_t) g * BLOCKS * STRIDE_I +
                                      (size_t) b * STRIDE_I + (size_t) k];
                    if (v > ar_max) { ar_max = v; }
                }
            }
        }
    }
    GGML_LOG_WARN("%s: [ingraph-verify] %s: gap=%.2fs ne=%lld npos=%zu "
                  "gen_ctr[max=%u min=%u] arrival[max_tok=%d] (first %d pos)\n",
                  __func__, tag, gap_s, (long long) ne, p->ingraph_pos.size(),
                  gc_max, gc_min, ar_max, npos);
    // Detail: full gen_ctr words for the first two positions (24 each).
    for (int pos = 0; pos < (npos < 2 ? npos : 2); ++pos) {
        char line[512];
        int  off = snprintf(line, sizeof(line),
                            "  [ingraph-verify]   gen_ctr[pos=%d] 24w [rank][blk]:",
                            pos);
        for (int r = 0; r < 3; ++r) {
            for (int b = 0; b < BLOCKS; ++b) {
                if (off >= (int) sizeof(line) - 12) { break; }
                off += snprintf(line + off, sizeof(line) - (size_t) off, " %u",
                                gc[(size_t) pos * 3 * BLOCKS +
                                   (size_t) r * BLOCKS + (size_t) b]);
            }
            if (off >= (int) sizeof(line) - 12) { break; }
        }
        GGML_LOG_WARN("%s\n", line);
    }
    // v0.7 (a): STABLE position identity = per-rank subgraph cgraph pointer.
    // Across re-captures of the same logical AR these pointers must stay
    // CONSTANT (GPU test #1); the volatile tensor data pointers change every
    // capture and are intentionally NOT part of the identity.
    for (int pos = 0; pos < (npos < 2 ? npos : 2); ++pos) {
        GGML_LOG_WARN("  [ingraph-verify]   cgraph_id[pos=%d] r0=%p r1=%p r2=%p ne=%lld\n",
                      pos,
                      p->ingraph_pos[pos].cgraph_id[0],
                      p->ingraph_pos[pos].cgraph_id[1],
                      p->ingraph_pos[pos].cgraph_id[2],
                      (long long) p->ingraph_pos[pos].ne);
    }
}

bool ggml_cuda_ar_allreduce(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        ggml_tensor           ** tensors) {
    GGML_ASSERT(p != nullptr);

    const int n = p->n_devices;
    GGML_ASSERT(n == 2 || n == 3);

    const ggml_type input_type = tensors[0]->type;
    const int64_t ne = ggml_nelements(tensors[0]);
    GGML_ASSERT(ne > 0);

    const size_t input_nbytes = ggml_nbytes(tensors[0]);

    // WARN (not INFO): the ggml-cuda INFO lines did not surface in the
    // user's console during the Option-A test; this probe must be visible
    // for acceptance.
    {
        static bool ar_probe_logged = false;
        if (!ar_probe_logged) {
            ar_probe_logged = true;
            GGML_LOG_WARN("%s: [probe] first AR call: type=%s, ne=%lld, input_nbytes=%zu "
                          "(sniper: hidden=%d, max_tok=%d, ubatch_max=%d)\n",
                          __func__, ggml_type_name(input_type), (long long) ne, input_nbytes,
                          GGML_AR_QWEN_HIDDEN, GGML_AR_QWEN_MAX_TOK, GGML_AR_QWEN_UBATCH_MAX);
        }
    }

    // Sniper: single F32 input type (Qwen3.8-27B residual stream).  Any other
    // type is a contract violation for this build; log once and use the
    // generic path.
    if (input_type != GGML_TYPE_F32) {
        static bool ar_type_err_logged = false;
        if (!ar_type_err_logged) {
            ar_type_err_logged = true;
            GGML_LOG_ERROR("%s: unsupported AR type %s (sniper build is F32-only); "
                           "ne=%lld, input_nbytes=%zu; using generic path\n",
                           __func__, ggml_type_name(input_type), (long long) ne, input_nbytes);
        }
        return false;
    }

    // Hard geometry cap: above this the hardcoded slabs overflow.
    if (ne > (int64_t) GGML_AR_QWEN_UBATCH_MAX * GGML_AR_QWEN_HIDDEN) {
        static bool ar_ne_err_logged = false;
        if (!ar_ne_err_logged) {
            ar_ne_err_logged = true;
            GGML_LOG_ERROR("%s: AR ne=%lld exceeds sniper cap %d (ubatch_max*hidden); "
                           "using generic path\n", __func__, (long long) ne,
                           GGML_AR_QWEN_UBATCH_MAX * GGML_AR_QWEN_HIDDEN);
        }
        return false;
    }

    // Hang already detected: route to the generic path until the watchdog
    // thread terminates the process (default) or a restart happens.
    if (p->degraded) {
        return false;
    }

    // Round 7 (c): in-graph gate.  When every rank's subgraph compute for
    // this AR ran inside a captured graph (CAPTURE) or a replay (REPLAY)
    // and the position is registered, the AR kernel was appended to the
    // capture (or is baked in) and has already been enqueued by the graph
    // launches -- nothing to dispatch here.  The first (DIRECT) call for a
    // tensor set -- and any later direct call after a CUDA-graph eviction --
    // falls through to the host-eager dispatch below and (re)registers the
    // position so the next capture bakes it.  The lookup is keyed on
    // (rank, tensor ptr, ne) (v0.4), so a shape whose append skipped the
    // bake is never treated as baked here (the v0.3 (ptr, rank)-only lookup
    // no-oped the ne=5120 final-batch AR whose kernel was never baked).
    if (p->ingraph_on && n == 3 && ne <= GGML_AR3_INGRAPH_MAX_NE) {
        // T25a-1: VERIFY canary (opt-in; GGML_CUDA_AR_INGRAPH_VERIFY=1).
        // This gate runs on the host for every in-graph decode AR
        // (128/token, DIRECT/CAPTURE/REPLAY alike) -- a reliable per-AR host
        // hook.  On an idle->resume transition (gap > verify_gap_s) dump S0,
        // then S1/S2 at +1s/+2s, to classify the /// root cause (H1a/H1b/H1c).
        if (p->verify_on) {
            const double now_t = std::chrono::duration<double>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
            const bool resume = (p->verify_last_t > 0.0) &&
                                (now_t - p->verify_last_t) > p->verify_gap_s;
            if (p->verify_total_dumped < GGML_CUDA_AR_VERIFY_DUMP_CAP) {
                if (resume) {
                    ggml_cuda_ar_ingraph_verify_dump(p, "S0-resume",
                                                     now_t - p->verify_last_t, ne);
                    p->verify_cycle_dumped   = 1;
                    p->verify_total_dumped++;
                    p->verify_next_dump_t = now_t + 1.0;
                } else if (p->verify_cycle_dumped > 0 &&
                           p->verify_cycle_dumped < 3 &&
                           now_t >= p->verify_next_dump_t) {
                    const char * tag = (p->verify_cycle_dumped == 1) ?
                                       "S1+1s" : "S2+2s";
                    ggml_cuda_ar_ingraph_verify_dump(p, tag,
                                                     now_t - p->verify_last_t, ne);
                    p->verify_cycle_dumped++;
                    p->verify_total_dumped++;
                    p->verify_next_dump_t = now_t + 1.0;
                }
            }
            p->verify_last_t = now_t;
        }
        int  baked_pos = -1;
        bool all_baked = true;
        for (int i = 0; i < 3; ++i) {
            // v0.8 (b): look up by the STABLE (cgraph id, ne) key -- the cgraph
            // id is stable across re-captures (T26a-confirmed), and ne
            // disambiguates the several batch sizes a single ggml_cgraph is
            // captured for (T26a ne-collision fix).
            const int have = ggml_cuda_ar_ingraph_lookup_by_cgraph_ne(p, i,
                                                                      p->ingraph_cgraph_id[i],
                                                                      ne);
            const int mode = p->ingraph_mode[i];
            if (have < 0 || (mode != 1 && mode != 2)) {
                all_baked = false;
                break;
            }
            if (baked_pos < 0) {
                baked_pos = have;
            } else if (have != baked_pos) {
                all_baked = false;
                break;
            }
        }
        // v0.6: re-capture/eviction canary hook (H2).  all_baked true->false =
        // REPLAY->DIRECT = a graph re-capture (e.g. KV shift / context change);
        // dump the AR token-protocol state right at the re-capture to catch a
        // gen_ctr/arrival desync the idle->resume hook would miss.
        if (p->verify_on) {
            const bool evict = p->verify_prev_all_baked && !all_baked;
            if (evict && p->verify_total_dumped < GGML_CUDA_AR_VERIFY_DUMP_CAP) {
                ggml_cuda_ar_ingraph_verify_dump(p, "EVICT-replay2direct",
                                                 0.0, ne);
                p->verify_total_dumped++;
            }
            p->verify_prev_all_baked = all_baked;
        }
        if (all_baked) {
            return true;
        }
        ggml_cuda_ar_ingraph_register(p, tensors, ne);
    }

    // Wire size (BF16) is what the PCIe paths move and what the slabs are
    // sized for.
    const size_t nbytes = (size_t) ne * GGML_AR_WIRE_BYTES;

    bool compute_flag[GGML_CUDA_MAX_DEVICES] = {};
    for (int i = 0; i < n; ++i) {
        compute_flag[i] = (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) != 0;
    }

    // Watchdog scope (round 4): armed from here to the function's exit
    // (RAII, depth counter -- see ggml_cuda_ar_wd_scope in allreduce.cuh).
    // Nested inside the graph-compute scope: the AR dispatch budget
    // (wd_budget_ms) is the smaller one, so the armed budget stays at the
    // AR budget while this region is open.  Covers both the N=3 dispatch
    // below and the 2-GPU paths (including the copy-engine host waits the
    // old publish-time arming never covered).
    ggml_cuda_ar_wd_scope wd_scope(p->wd_budget_ms);

    // N=3 (S4 Phase 1): hub-and-spoke 2-round, F32 wire for all sizes
    // (decode and prefill).  Early return -- the BF16-wire paths below are
    // the 2-GPU sniper's.
    if (n == 3) {
        return ggml_cuda_ar_allreduce_3r(p, backends, tensors, ne, compute_flag);
    }

    // Copy-engine path for prefill-sized tensors (wire >= 1 MB).  Every AR
    // size is covered without a butterfly fallback (sniper constraint #3).
    const bool use_copy_engine = nbytes >= GGML_AR_COPY_THRESHOLD;

    bool ok = true;
    if (use_copy_engine) {
        // Pre-convert F32 -> BF16 into the FIXED dev_tmp scratch (sniper:
        // replaces the upstream per-call pool-allocated bf16_tmp).  dev_tmp
        // doubles as the copy-engine H2D destination; the fences:
        //   - same compute stream: the conversion is enqueued after this
        //     device's prior add_kernel (which read dev_tmp), and the compute
        //     stream waited on the prior AR's h2d event before that
        //     add_kernel -- so it cannot race the previous AR's H2D either.
        //   - copy_impl stage 1's wait_for_compute records ev.app on the
        //     compute stream after the conversion, before the D2H reads
        //     dev_tmp.
        //   - copy_impl stage 2's H2D waits on dev_tmp_kernel_done before
        //     overwriting dev_tmp with the peer's BF16.
        to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
        for (int i = 0; i < n; ++i) {
            auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
            GGML_ASSERT(cuda_ctx->device == p->devices[i]);
            ggml_cuda_set_device(p->devices[i]);
            cudaStream_t stream = cuda_ctx->stream();
            if (compute_flag[i]) {
                to_bf16(tensors[i]->data,
                        reinterpret_cast<nv_bfloat16 *>(p->dev_tmp[i]),
                        ne, stream);
                CUDA_CHECK(cudaGetLastError());
            } else {
                // Inactive shards contribute zeros: zero both the F32
                // accumulator (the add kernel reads dst) and the BF16 wire.
                CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0,
                                           (size_t) ne * GGML_AR_ELEM_BYTES, stream));
                CUDA_CHECK(cudaMemsetAsync(p->dev_tmp[i], 0, nbytes, stream));
            }
        }

        nv_bfloat16 * src[GGML_CUDA_MAX_DEVICES] = {};
        float *       dst[GGML_CUDA_MAX_DEVICES] = {};
        for (int i = 0; i < n; ++i) {
            src[i] = reinterpret_cast<nv_bfloat16 *>(p->dev_tmp[i]);
            dst[i] = static_cast<float *>(tensors[i]->data);
        }
        ok = ggml_cuda_ar_allreduce_copy_outer(p, backends, src, dst, ne);
    } else {
        // host_buf carries the BF16 wire; max_chunk_elems is the count that
        // fits in one slot (sniper: 80 KB / 2 B = 40 960 elements = 8 tokens).
        const size_t max_chunk_elems = p->buf_bytes / GGML_AR_WIRE_BYTES;

        // Chunked kernel path runs entirely on the caller's compute stream:
        // since AR is a barrier here, same-stream ordering subsumes any
        // cross-stream event handshake that the copy-engine path needs, and
        // skips the cross-stream scheduling overhead that was hurting the
        // small-tensor (tg) latency on the AR-stream variant.  Only ev.ker is
        // still recorded at end-of-AR for acquire_slot's pool-wraparound check.
        for (int64_t chunk_start = 0; chunk_start < ne; chunk_start += (int64_t) max_chunk_elems) {
            const size_t remaining_elems = (size_t) (ne - chunk_start);
            const size_t chunk_elems = remaining_elems < max_chunk_elems ? remaining_elems : max_chunk_elems;

            const auto [slot, token] = ggml_cuda_ar_acquire_slot(p);

            for (int i = 0; i < n; ++i) {
                const int peer = 1 - i;  // valid for n == 2 only
                ggml_cuda_set_device(p->devices[i]);
                auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
                GGML_ASSERT(cuda_ctx->device == p->devices[i]);
                cudaStream_t stream = cuda_ctx->stream();

                float * data = static_cast<float *>(tensors[i]->data) + chunk_start;

                // Match NCCL/meta-backend semantics: inactive shards
                // contribute zeros (F32 input).
                if (!compute_flag[i]) {
                    CUDA_CHECK(cudaMemsetAsync(data, 0, chunk_elems * GGML_AR_ELEM_BYTES, stream));
                }

                ggml_cuda_ar_kernel_f32bf16<<<dim3(GGML_AR_BLOCKS), dim3(GGML_AR_THREADS), 0, stream>>>(
                    data,
                    data,
                    reinterpret_cast<nv_bfloat16 *>(p->host_buf[i].dev + (size_t) slot * p->buf_bytes),
                    reinterpret_cast<const nv_bfloat16 *>(p->host_buf[peer].dev + (size_t) slot * p->buf_bytes),
                    static_cast<int>(chunk_elems),
                    ggml_cuda_ar_arrival_ptr(p, slot, i),
                    ggml_cuda_ar_arrival_ptr(p, slot, peer),
                    token,
                    p->wd_spin_ns,
                    p->wd_fake_hang);

                CUDA_CHECK(cudaGetLastError());

                // Record ker on every chunk: the pool-wraparound sync in
                // acquire_slot relies on it to fence slot reuse across ranks
                // (identical behavior for the single-chunk 2-GPU case).
                CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].ker, stream));
            }
        }
    }

    // (Host watchdog: armed/disarmed by wd_scope for the whole call -- no
    // publish-time arming; see ggml_cuda_ar_wd_scope.)
    return ok;
}

#else // defined(GGML_USE_MUSA)

// MUSA lacks the host-mapped pinned-memory APIs (cudaHostAllocPortable
// / cudaHostAllocMapped / cudaHostGetDevicePointer) and a device-side
// sleep intrinsic that this implementation relies on, so the internal
// AllReduce is unavailable there. The dispatcher in ggml-cuda.cu treats
// a nullptr pipeline as "init failed" and silently falls back to the meta
// backend's generic AllReduce.
ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_init(const int *, size_t) {
    return nullptr;
}
void ggml_cuda_ar_pipeline_free(ggml_cuda_ar_pipeline *) {
}
bool ggml_cuda_ar_allreduce(ggml_cuda_ar_pipeline *, ggml_backend_t *, ggml_tensor **) {
    return false;
}
int ggml_cuda_ar_wd_budget_ms() {
    return 0;
}
void ggml_cuda_ar_ingraph_append(ggml_backend_cuda_context *, const float *, int64_t,
                                 const void *) {
}
void ggml_cuda_ar_ingraph_set_mode(int, int, const void *) {
}
ggml_cuda_ar_wd_scope::ggml_cuda_ar_wd_scope(int) {
}
ggml_cuda_ar_wd_scope::~ggml_cuda_ar_wd_scope() {
}

#endif // !defined(GGML_USE_MUSA)
