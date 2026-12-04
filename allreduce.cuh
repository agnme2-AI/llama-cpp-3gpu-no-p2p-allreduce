#pragma once

#include "common.cuh"
#include "ggml-backend-impl.h"

#include <cstddef>

// Opaque pipeline context -- owns all pinned buffers, streams, and events.
struct ggml_cuda_ar_pipeline;

// Allocate a pipeline for n_devices GPUs.
// devices[] holds the GPU device IDs in rank order.
// Returns nullptr on allocation failure.
ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_init(
    const int * devices, size_t n_devices);

// Release all resources owned by the pipeline.
void ggml_cuda_ar_pipeline_free(ggml_cuda_ar_pipeline * pipeline);

// Execute an in-place AllReduce (sum) across tensors[0..n_devices-1].
// tensors[i] must live on the device managed by backends[i] and be
// contiguous F32, F16, or BF16.
// Preconditions are checked by the CUDA comm dispatcher before calling this.
// Returns true once the reduction work has been enqueued successfully.
bool ggml_cuda_ar_allreduce(
    ggml_cuda_ar_pipeline * pipeline,
    ggml_backend_t        * backends,
    ggml_tensor           ** tensors);

// WDDM TDR watchdog (round 4, 2026-10-29): RAII scope arming the pure-CPU
// watchdog for one host-blocking CUDA region.  The host can block in ANY
// CUDA driver call once the GPU command queue is saturated by a hung AR
// kernel -- not only inside the AR dispatch (round 3's call-scope was too
// narrow: the fake-hang server hung in a compute launch with the AR scope
// already disarmed, Test B'').  Armed regions:
//   - the AR dispatch itself            (budget = AR budget)
//   - ggml_backend_cuda_graph_compute   (same budget: host-side submission
//                                         normally takes a few ms)
//   - ggml_backend_cuda_synchronize     (10x the AR budget: the stream sync
//                                         legitimately waits up to ~4s for a
//                                         2048-token prefill ubatch to drain)
// Regions nest via a depth counter; the watchdog fires when depth > 0 and
// the time since the outermost arm exceeds the smallest armed budget.
// No-op when no AR pipeline exists or GGML_CUDA_AR_SPIN_BUDGET_MS=0.
class ggml_cuda_ar_wd_scope {
public:
    explicit ggml_cuda_ar_wd_scope(int budget_ms);
    ~ggml_cuda_ar_wd_scope();
};

// The AR pipeline's watchdog budget in ms (0 = watchdog disabled or no
// pipeline exists).  Used by ggml-cuda.cu to size the outer scopes.
int ggml_cuda_ar_wd_budget_ms();

// Round 7 (c): in-graph AllReduce (decode-only, opt-in via
// GGML_CUDA_AR_INGRAPH=1).  Appends this rank's AR kernel to the capturing
// stream at the end of a graph capture (data/ne = the subgraph cgraph's
// last node on this rank's device).  No-op unless the pipeline exists,
// in-graph is enabled, the position is registered, and the size is
// decode-sized; the matching no-op gate lives in ggml_cuda_ar_allreduce.
struct ggml_backend_cuda_context;
void ggml_cuda_ar_ingraph_append(ggml_backend_cuda_context * cuda_ctx,
                                 const float * data, int64_t ne,
                                 const void * cgraph_id);

// Per-rank mode for the in-graph no-op gate: 0 = DIRECT (host-eager AR),
// 1 = CAPTURE, 2 = REPLAY.  Called from ggml_backend_cuda_graph_compute
// before each subgraph compute.
void ggml_cuda_ar_ingraph_set_mode(int device, int mode, const void * cgraph_id);

// Round 9 (2026-11-02): global per-token heartbeat + stage + active, for the
// expanded watchdog that catches a hang in ANY region -- including the
// per-token D2H extract / blocking sync that sits at wd_depth==0 and the
// depth-counted watchdog never arms (the T27d-3 silent-death blind spot).
// Process-wide (no pipeline arg): the llama-server decode loop updates the
// heartbeat + active flag, ggml-cuda.cu sets the stage, and the AR watchdog
// thread (allreduce.cu) checks them.  All extern "C" so llama-server (a
// separate translation unit that does not include this header) can call them.
enum ggml_cuda_ar_stage : int {
    GGML_CUDA_AR_STAGE_IDLE        = 0,
    GGML_CUDA_AR_STAGE_PREFILL     = 1,
    GGML_CUDA_AR_STAGE_FORWARD     = 2,
    GGML_CUDA_AR_STAGE_AR_DISPATCH = 3,
    GGML_CUDA_AR_STAGE_SYNC        = 4,
    GGML_CUDA_AR_STAGE_D2H         = 5,   // per-token extract (blind spot)
    GGML_CUDA_AR_STAGE_D2H_DONE    = 6,
};
extern "C" {
void         ggml_cuda_ar_heartbeat_update();
void         ggml_cuda_ar_stage_set(int stage);
void         ggml_cuda_ar_set_active(bool active);
const char * ggml_cuda_ar_stage_name(int stage);
}

