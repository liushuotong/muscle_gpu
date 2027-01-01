#pragma once

// One CTA walks each pair, with five states [M, IX, IY, JX, JY] per cell.
// The full grid remains available for debug exports.

#include <cuda_runtime.h>

#include <cstdint>
#include <string>

#include "gpu/cuda_context.h"  // CudaCheck() for the launch helpers

namespace muscle_gpu {

struct DevicePairParams {
    float log_zero;         // LOG_ZERO as compiled on the host
    float start[5];         // HMMSTATE order
    float trans[25];        // src*5 + dst
    const float *ins;       // 256 entries
    const float *match;     // 65536 entries, x*256 + y
};

struct DeviceBatch {
    const uint8_t *pool_bytes;
    const uint64_t *pool_offsets;   // n+1
    const uint32_t *seq_x;          // per job
    const uint32_t *seq_y;
    const uint32_t *len_x;
    const uint32_t *len_y;
    const uint64_t *fwd_off;        // element offsets into arena
    const uint64_t *bwd_off;
    const uint64_t *q_off;
    float *arena;
    float *z_out;                   // per job, total probability Z
    int n_jobs;
    bool full_grid;
    unsigned shared_bytes; // per CTA, zero selects the arena
};

// All lanes, including idle lanes at the edges, reach the same barrier.
__device__ __forceinline__ void SyncPairDiagonal() {
    if (blockDim.x == 32)
        __syncwarp();
    else
        __syncthreads();
}

// Use the shorter coordinate as a collision-free lane index on each
// diagonal. Keep d, d-1 and d-2 distinct, including boundary cells.
template<bool Full>
__device__ __forceinline__ float *PairCell(float *base, int i, int j, int lx, int ly) {
    if constexpr (Full)
        return base + 5 * (size_t(i) * (ly + 1) + j);
    const size_t width = size_t(lx < ly ? lx : ly) + 1;
    const size_t lane = lx < ly ? i : j;
    return base + 5 * ((unsigned(i + j) % 3u) * width + lane);
}

// Launch one CTA per job; `block_threads` must be a multiple of 32 (default 128).
bool LaunchForward(const DevicePairParams &params, const DeviceBatch &batch,
                   int block_threads, cudaStream_t stream, std::string &err);
bool LaunchBackward(const DevicePairParams &params, const DeviceBatch &batch,
                    int block_threads, cudaStream_t stream, std::string &err);
// q(i,j) = F_M(i+1,j+1) + B_M(i+1,j+1) - Z, row-major, plus Z per job (computed by
// one lane per CTA in HMMSTATE order, exactly like CalcTotalProbFlat).
bool LaunchPosteriorQ(const DevicePairParams &params, const DeviceBatch &batch,
                      int block_threads, cudaStream_t stream, std::string &err);

} // namespace muscle_gpu
