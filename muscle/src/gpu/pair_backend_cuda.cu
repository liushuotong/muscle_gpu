// CUDA pair backend v1 (T04/T05/T06).
//
// Scope: the ordinary amino-acid pair posterior used by MPCFlat::CalcPosteriors.
// Compact jobs can omit log scores already mapped to zero by the CPU.
// The host retains expf, expected-accuracy scoring and sparse conversion.
// GPU consistency is a separate step after every pair has been committed.
//
// Ownership and lifetime rules:
//   * one context/stream/arena per backend instance; no per-pair context or
//     allocation, and no cross-thread submission (the coordinator thread calls
//     RunBatch from MPCFlat::CalcPosteriors);
//   * standalone direct CSR dispatch owns a single immutable pool and model
//     for the lifetime of this backend. Other callers revalidate and upload
//     on each batch, including Super5 and diagnostics;
//   * RunBatch is synchronous: it returns only after every device->host copy has
//     completed, so no device view escapes.

#include <cuda_runtime.h>

#include <cstdio>
#include <algorithm>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "gpu/backend_registry.h"
#include "gpu/cuda_context.h"
#include "gpu/hmm_snapshot.h"
#include "gpu/pair_backend_cpu.h"
#include "gpu/pair_kernels.cuh"
#include "gpu/pair_reference.h"
#include "gpu/posterior_finalize.h"
#include "gpu/stage_trace.h"

namespace muscle_gpu {

namespace {

const int kBlockThreads = 128;
const uint64_t kModelBytes = uint64_t(65536 + 256) * sizeof(float);
const size_t kAlign = 256;

// A warp reserves consecutive slots for scores retained by the existing
// host log threshold. Positions are unique, so reservation order never
// changes arithmetic. If the scratch buffer fills we use the full plane.
__global__ void SelectQ(const float *q, unsigned n, float cutoff, SelectedQ *out, unsigned capacity,
                        unsigned *count) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned lane = threadIdx.x & 31;
    const bool keep = i < n && !(q[i] < cutoff);
    const unsigned mask = __ballot_sync(0xffffffffu, keep);
    if (!mask)
        return;
    unsigned first = 0;
    if (!lane)
        first = atomicAdd(count, __popc(mask));
    first = __shfl_sync(0xffffffffu, first, 0);
    if (keep) {
        const unsigned k = first + __popc(mask & ((1u << lane) - 1u));
        if (k < capacity)
            out[k] = {i, q[i]};
    }
}

struct ArenaLayout {
    uint64_t fwd_off;   // element offsets (floats) into the float region
    uint64_t bwd_off;
    uint64_t q_off;
};

class CudaPairBackend : public PairBackend, public PairBackendDebug {
public:
    explicit CudaPairBackend(const BackendConfig &config)
        : m_Config(config), m_LastDumpValid(false) {}

    ~CudaPairBackend() override {
        if (m_Pinned) cudaFreeHost(m_Pinned);
    }

    bool Init(std::string &err) {
        if (!m_Ctx.Init(m_Config.device, m_Config.device_budget_bytes, err))
            return false;
        DeviceMemoryInfo info;
        if (!QueryDeviceMemory(m_Config.device, info, err))
            return false;
        if (m_Config.device_budget_bytes > info.free_bytes) {
            char buf[256];
            snprintf(buf, sizeof(buf),
                     "configured device budget %llu MiB exceeds free memory %llu MiB",
                     (unsigned long long)(m_Config.device_budget_bytes / (1024 * 1024)),
                     (unsigned long long)(info.free_bytes / (1024 * 1024)));
            err = buf;
            return false;
        }
        m_FreeBytes = info.free_bytes;
        m_TotalBytes = info.total_bytes;
        m_DeviceName = info.name;
        return true;
    }

    const char *BackendName() const override { return "cuda-pair-v1"; }

    std::vector<PairResult> RunBatch(const HmmSnapshot &hmm, const SequencePool &pool,
                                     const std::vector<PairJob> &jobs) override {
        std::vector<PairResult> results;

        std::string err;
        if (!ValidatePoolAndJobs(pool, jobs, err)) {
            for (size_t k = 0; k < jobs.size(); ++k)
                results.push_back(MakeResult(jobs[k], PairStatus::InvalidInput, err));
            return results;
        }

        // Only the per-alignment dispatcher opts into immutable inputs.
        // Verification and general-purpose callers always use live checks.
        const bool fixed = m_Config.direct_sparse && !m_Config.verify && UseCompactPairs();
        const bool reuse = fixed && m_Pool == &pool && m_Model == &hmm;
        if (!reuse && !HmmSnapshotMatchesCurrent(hmm, err)) {
            for (size_t k = 0; k < jobs.size(); ++k)
                results.push_back(MakeResult(jobs[k], PairStatus::CpuFallback,
                                             "snapshot mismatch: " + err));
            return results;
        }

        const uint64_t required = RequiredBytes(pool, jobs);
        if (required > m_Config.device_budget_bytes) {
            char buf[256];
            snprintf(buf, sizeof(buf),
                     "batch needs %llu MiB but the device budget is %llu MiB",
                     (unsigned long long)(required / (1024 * 1024)),
                     (unsigned long long)(m_Config.device_budget_bytes / (1024 * 1024)));
            for (size_t k = 0; k < jobs.size(); ++k)
                results.push_back(MakeResult(jobs[k], PairStatus::ResourceError, buf));
            return results;
        }

        uint64_t cells = 0;
        for (const auto &job : jobs)
            cells += uint64_t(job.len_x) * job.len_y;
        // Optional staging is never a reason to reject an otherwise valid job.
        const uint64_t spare = m_Config.device_budget_bytes - required;
        unsigned capacity = 0;
        if (UseCompactPairs() && cells <= 0xffffff00ull && spare > 1024)
            capacity = unsigned(std::min<uint64_t>(cells / 8, (spare - 1024) / sizeof(SelectedQ)));
        auto &arena = m_Ctx.Arena();
        // A growth frees the original device storage, even if an optional
        // reservation fails. Invalidate before trying either reservation.
        if (!reuse || required + (capacity ? 1024 + uint64_t(capacity)*sizeof(SelectedQ) : 0)
                     > arena.Capacity())
            m_Resident = false;
        if (capacity && !arena.Reserve(size_t(required + 1024 + capacity * sizeof(SelectedQ)),
                                       size_t(m_Config.device_budget_bytes), err)) {
            capacity = 0;
            if (cudaPeekAtLastError() == cudaErrorMemoryAllocation)
                cudaGetLastError();
            err.clear();
        }
        if (!arena.Reserve(size_t(required), size_t(m_Config.device_budget_bytes), err)) {
            for (size_t k = 0; k < jobs.size(); ++k)
                results.push_back(MakeResult(jobs[k], PairStatus::ResourceError, err));
            return results;
        }

        if (!UploadAndLaunch(hmm, pool, jobs, capacity, err)) {
            for (size_t k = 0; k < jobs.size(); ++k)
                results.push_back(MakeResult(jobs[k], PairStatus::DeviceError, err));
            return results;
        }

        if (fixed) {
            m_Pool = &pool;
            m_Model = &hmm;
            m_Resident = true;
        }

        // ---- host finalization: thresholds, expf, EA (CPU semantics) ----
        results.resize(jobs.size());
        if (UseCompactPairs()) {
            StageTrace::Scope finalize("pair_backend.host_finalize", "cpu");
            if (!m_Direct || m_Config.verify)
                FinalizeBatch(jobs, m_HostQ.data(), m_HostQOffsets,
                              hmm.min_sparse_score, results, m_Config.host_workers);
            if (m_Direct) {
                SelectedView view(m_Transfer, m_Count, size_t(cells));
                FinalizeSelectedBatch(jobs, view, m_HostQOffsets, results, m_Config.host_workers,
                                      m_Config.verify);
            }
        }
        for (size_t k = 0; k < jobs.size(); ++k) {
            PairResult &r = MakeInto(results[k], jobs[k]);
            const size_t cells = size_t(jobs[k].len_x) * size_t(jobs[k].len_y);
            if (!UseCompactPairs()) {
                FinalizePostFromQ(m_HostQ.data() + m_HostQOffsets[k], jobs[k].len_x,
                                  jobs[k].len_y, hmm.min_sparse_score, r.post);
                r.ea = ComputeEaFromPost(r.post.data(), jobs[k].len_x, jobs[k].len_y);
            }
            if (m_Config.verify || m_Config.debug_dump_fb)
                r.q.assign(m_HostQ.begin() + m_HostQOffsets[k],
                           m_HostQ.begin() + m_HostQOffsets[k] + cells);
            r.used = BackendKind::Gpu;
            r.status = PairStatus::Ok;
            r.reason.clear();
        }

        return results;
    }

    bool DumpLastBatch(const std::string &dir, std::string &err) override {
        err.clear();
        if (!m_LastDumpValid) {
            err = "no debug dump captured (enable config.debug_dump_fb)";
            return false;
        }
        const size_t n = m_DumpLenX.size();
        for (size_t k = 0; k < n; ++k) {
            char suffix[64];
            if (n == 1)
                suffix[0] = '\0';
            else
                snprintf(suffix, sizeof(suffix), "_pair%06u", m_DumpPairIndex[k]);
            if (!WriteFloatFile(dir, "fwd", suffix, m_DumpFwd[k], err))
                return false;
            if (!WriteFloatFile(dir, "bwd", suffix, m_DumpBwd[k], err))
                return false;
            if (!WriteFloatFile(dir, "q", suffix, m_DumpQ[k], err))
                return false;
            if (!WriteFloatFile(dir, "z", suffix, m_DumpZ[k], err))
                return false;
        }
        return true;
    }

    bool DescribeDevice(std::string &json_text, std::string &err) override {
        err.clear();
        char buf[768];
        snprintf(buf, sizeof(buf),
                 "{\"backend\":\"cuda-pair-v1\",\"device\":%d,\"name\":\"%s\","
                 "\"cc_major\":%d,\"cc_minor\":%d,\"sm_count\":%d,"
                 "\"budget_bytes\":%llu,\"device_free_bytes\":%llu,"
                 "\"device_total_bytes\":%llu,\"arena_capacity\":%zu,"
                 "\"arena_peak\":%zu,\"block_threads\":%d}",
                 m_Config.device, m_DeviceName.c_str(), m_Ctx.Props().major,
                 m_Ctx.Props().minor, m_Ctx.Props().multiProcessorCount,
                 (unsigned long long)m_Config.device_budget_bytes,
                 (unsigned long long)m_FreeBytes, (unsigned long long)m_TotalBytes,
                 m_Ctx.Arena().Capacity(), m_Ctx.Arena().PeakUsed(), kBlockThreads);
        json_text = buf;
        return true;
    }

private:
    static PairResult MakeResult(const PairJob &job, PairStatus status,
                                 const std::string &reason) {
        PairResult r;
        r.job_id = job.job_id;
        r.pair_index = job.pair_index;
        r.len_x = job.len_x;
        r.len_y = job.len_y;
        r.used = BackendKind::Gpu;
        r.status = status;
        r.reason = reason;
        return r;
    }

    static PairResult &MakeInto(PairResult &r, const PairJob &job) {
        r.job_id = job.job_id;
        r.pair_index = job.pair_index;
        r.len_x = job.len_x;
        r.len_y = job.len_y;
        return r;
    }

    bool UseCompactPairs() const {
        return m_Config.compact_pairs && !m_Config.debug_dump_fb;
    }

    uint64_t RequiredBytes(const SequencePool &pool,
                           const std::vector<PairJob> &jobs) const {
        uint64_t bytes = BatchOverheadBytes(pool);
        for (const auto &job : jobs)
            bytes += EstimatePairWorkspaceBytes(job.len_x, job.len_y, UseCompactPairs());
        return bytes;
    }

    bool UploadAndLaunch(const HmmSnapshot &hmm, const SequencePool &pool,
                         const std::vector<PairJob> &jobs, unsigned capacity, std::string &err) {
        err.clear();
        DeviceArena &arena = m_Ctx.Arena();
        arena.Reset();

        float *d_match = static_cast<float *>(arena.Alloc(sizeof(float) * 65536, kAlign));
        float *d_ins = static_cast<float *>(arena.Alloc(sizeof(float) * 256, kAlign));
        uint8_t *d_pool = static_cast<uint8_t *>(arena.Alloc(pool.bytes.size(), kAlign));
        uint64_t *d_offsets = static_cast<uint64_t *>(
            arena.Alloc(sizeof(uint64_t) * pool.offsets.size(), kAlign));
        const size_t n = jobs.size();
        uint32_t *d_seq_x = static_cast<uint32_t *>(arena.Alloc(sizeof(uint32_t) * n, kAlign));
        uint32_t *d_seq_y = static_cast<uint32_t *>(arena.Alloc(sizeof(uint32_t) * n, kAlign));
        uint32_t *d_len_x = static_cast<uint32_t *>(arena.Alloc(sizeof(uint32_t) * n, kAlign));
        uint32_t *d_len_y = static_cast<uint32_t *>(arena.Alloc(sizeof(uint32_t) * n, kAlign));
        uint64_t *d_fwd_off = static_cast<uint64_t *>(arena.Alloc(sizeof(uint64_t) * n, kAlign));
        uint64_t *d_bwd_off = static_cast<uint64_t *>(arena.Alloc(sizeof(uint64_t) * n, kAlign));
        uint64_t *d_q_off = static_cast<uint64_t *>(arena.Alloc(sizeof(uint64_t) * n, kAlign));
        float *d_z = static_cast<float *>(arena.Alloc(sizeof(float) * n, kAlign));
        if (d_match == nullptr || d_ins == nullptr || d_pool == nullptr ||
            d_offsets == nullptr || d_seq_x == nullptr || d_seq_y == nullptr ||
            d_len_x == nullptr || d_len_y == nullptr || d_fwd_off == nullptr ||
            d_bwd_off == nullptr || d_q_off == nullptr || d_z == nullptr) {
            err = "device arena exhausted while allocating batch metadata";
            return false;
        }

        // The rolling state is private to a CTA. Use at most 15 KiB of
        // shared memory for three diagonals of five states each. Both
        // passes use the same layout, with only M/Q needing to persist.
        uint32_t shorter = 0;
        for (const auto &job : jobs)
            shorter = std::max(shorter, std::min(job.len_x, job.len_y));
        const unsigned shared_bytes = UseCompactPairs() && shorter < 256
            ? unsigned(RollingStateFloats(shorter, shorter) * sizeof(float)) : 0;

        // Per-job F/B/q regions (float element offsets inside one float region).
        uint64_t float_cursor = 0;
        std::vector<ArenaLayout> layout(n);
        for (size_t k = 0; k < n; ++k) {
            const auto &job = jobs[k];
            layout[k].fwd_off = float_cursor;
            if (!UseCompactPairs()) {
                const uint64_t states = 5ull * (uint64_t(job.len_x) + 1) * (uint64_t(job.len_y) + 1);
                float_cursor += states;
                layout[k].bwd_off = float_cursor;
                float_cursor += states;
            } else {
                layout[k].bwd_off = float_cursor;
                if (!shared_bytes)
                    float_cursor += RollingStateFloats(job.len_x, job.len_y);
            }
        }
        // The contiguous q region also allows one transfer for dense data.
        const uint64_t q_base = float_cursor;
        for (size_t k = 0; k < n; ++k) {
            layout[k].q_off = float_cursor;
            float_cursor += uint64_t(jobs[k].len_x) * uint64_t(jobs[k].len_y);
        }
        float *d_floats =
            static_cast<float *>(arena.Alloc(sizeof(float) * size_t(float_cursor), kAlign));
        if (d_floats == nullptr) {
            err = "device arena exhausted while allocating pair workspaces";
            return false;
        }
        // Remembered for the debug dump: fwd_off/bwd_off/q_off are element offsets
        // inside this float region, not inside the whole arena.
        m_LastFloatBase = d_floats;

        std::vector<uint32_t> h_seq_x(n), h_seq_y(n), h_len_x(n), h_len_y(n);
        std::vector<uint64_t> h_fwd_off(n), h_bwd_off(n), h_q_off(n);
        for (size_t k = 0; k < n; ++k) {
            h_seq_x[k] = jobs[k].seq_x;
            h_seq_y[k] = jobs[k].seq_y;
            h_len_x[k] = jobs[k].len_x;
            h_len_y[k] = jobs[k].len_y;
            h_fwd_off[k] = layout[k].fwd_off;
            h_bwd_off[k] = layout[k].bwd_off;
            h_q_off[k] = layout[k].q_off;
        }

        cudaStream_t stream = m_Ctx.Stream();
        {
            StageTrace::Scope scope("pair_backend.h2d", BackendName());
            scope.SetBytes((m_Resident ? 0 : kModelBytes + pool.bytes.size() +
                            sizeof(uint64_t) * pool.offsets.size()) + 40 * n);
            if (!m_Resident) {
                if (!CudaCheck(cudaMemcpyAsync(d_match, hmm.match.data(), sizeof(float) * 65536,
                                               cudaMemcpyHostToDevice, stream),
                               "copy match scores", err))
                    return false;
                if (!CudaCheck(cudaMemcpyAsync(d_ins, hmm.ins.data(), sizeof(float) * 256,
                                               cudaMemcpyHostToDevice, stream),
                               "copy insert scores", err))
                    return false;
                if (!CudaCheck(cudaMemcpyAsync(d_pool, pool.bytes.data(), pool.bytes.size(),
                                               cudaMemcpyHostToDevice, stream),
                               "copy sequence pool", err))
                    return false;
                if (!CudaCheck(cudaMemcpyAsync(d_offsets, pool.offsets.data(),
                                               sizeof(uint64_t) * pool.offsets.size(),
                                               cudaMemcpyHostToDevice, stream),
                               "copy pool offsets", err))
                    return false;
            }
            if (!CudaCheck(cudaMemcpyAsync(d_seq_x, h_seq_x.data(), sizeof(uint32_t) * n,
                                           cudaMemcpyHostToDevice, stream),
                           "copy job seq_x", err) ||
                !CudaCheck(cudaMemcpyAsync(d_seq_y, h_seq_y.data(), sizeof(uint32_t) * n,
                                           cudaMemcpyHostToDevice, stream),
                           "copy job seq_y", err) ||
                !CudaCheck(cudaMemcpyAsync(d_len_x, h_len_x.data(), sizeof(uint32_t) * n,
                                           cudaMemcpyHostToDevice, stream),
                           "copy job len_x", err) ||
                !CudaCheck(cudaMemcpyAsync(d_len_y, h_len_y.data(), sizeof(uint32_t) * n,
                                           cudaMemcpyHostToDevice, stream),
                           "copy job len_y", err) ||
                !CudaCheck(cudaMemcpyAsync(d_fwd_off, h_fwd_off.data(),
                                           sizeof(uint64_t) * n, cudaMemcpyHostToDevice,
                                           stream),
                           "copy fwd offsets", err) ||
                !CudaCheck(cudaMemcpyAsync(d_bwd_off, h_bwd_off.data(),
                                           sizeof(uint64_t) * n, cudaMemcpyHostToDevice,
                                           stream),
                           "copy bwd offsets", err) ||
                !CudaCheck(cudaMemcpyAsync(d_q_off, h_q_off.data(), sizeof(uint64_t) * n,
                                           cudaMemcpyHostToDevice, stream),
                           "copy q offsets", err))
                return false;
        }

        DevicePairParams params;
        params.log_zero = hmm.log_zero;
        for (unsigned s = 0; s < 5; ++s)
            params.start[s] = hmm.start[s];
        for (unsigned t = 0; t < 25; ++t)
            params.trans[t] = hmm.trans[t];
        params.ins = d_ins;
        params.match = d_match;

        DeviceBatch batch;
        batch.pool_bytes = d_pool;
        batch.pool_offsets = d_offsets;
        batch.seq_x = d_seq_x;
        batch.seq_y = d_seq_y;
        batch.len_x = d_len_x;
        batch.len_y = d_len_y;
        batch.fwd_off = d_fwd_off;
        batch.bwd_off = d_bwd_off;
        batch.q_off = d_q_off;
        batch.arena = d_floats;
        batch.z_out = d_z;
        batch.n_jobs = int(n);
        batch.full_grid = !UseCompactPairs();
        batch.shared_bytes = shared_bytes;

        const bool trace = StageTrace::Instance().IsOpen();
        cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
        if (trace) {
            if (!CudaCheck(cudaEventCreate(&ev_start), "create start event", err) ||
                !CudaCheck(cudaEventCreate(&ev_stop), "create end event", err)) {
                if (ev_start) cudaEventDestroy(ev_start);
                return false;
            }
            cudaEventRecord(ev_start, stream);
        }
        const int threads = shorter < 32 ? 32 :
                            (shared_bytes && shorter < 64 ? 64 : kBlockThreads);
        bool ok = LaunchForward(params, batch, threads, stream, err);
        if (ok)
            ok = LaunchBackward(params, batch, threads, stream, err);
        if (ok && batch.full_grid)
            ok = LaunchPosteriorQ(params, batch, threads, stream, err);
        // The count or data transfer waits on this same stream. Do not
        // introduce an additional synchronization just to time an untraced run.
        if (trace) {
            cudaEventRecord(ev_stop, stream);
            if (ok) ok = CudaCheck(cudaStreamSynchronize(stream), "kernel synchronize", err);
            if (ok) {
                float ms = 0;
                ok = CudaCheck(cudaEventElapsedTime(&ms, ev_start, ev_stop), "kernel timing", err);
                StageTrace::Scope scope("pair_backend.kernels", BackendName());
                scope.SetDeviceMs(double(ms));
            }
            cudaEventDestroy(ev_start);
            cudaEventDestroy(ev_stop);
        }
        if (!ok) return false;

        // ---- device -> host: q (and Z for dumps) ----
        m_HostQOffsets.assign(n, 0);
        size_t total_cells = 0;
        for (size_t k = 0; k < n; ++k) {
            m_HostQOffsets[k] = total_cells;
            total_cells += size_t(jobs[k].len_x) * size_t(jobs[k].len_y);
        }
        m_Direct = false;
        {
            StageTrace::Scope scope("pair_backend.d2h", BackendName());
            const float *device_q = d_floats + q_base;
            unsigned count = 0;
            SelectedQ *packed = nullptr;
            if (capacity) {
                auto *counter = static_cast<unsigned *>(arena.Alloc(sizeof(unsigned), kAlign));
                packed = static_cast<SelectedQ *>(arena.Alloc(capacity * sizeof(SelectedQ), kAlign));
                if (!counter || !packed) {
                    err = "device arena exhausted during q selection";
                    return false;
                }
                if (!CudaCheck(cudaMemsetAsync(counter, 0, sizeof(unsigned), stream),
                               "zero selected q count", err))
                    return false;
                SelectQ<<<unsigned((total_cells + 255) / 256), 256, 0, stream>>>(
                    device_q, unsigned(total_cells), hmm.min_sparse_score, packed, capacity, counter);
                if (!CudaCheck(cudaGetLastError(), "select q", err) ||
                    !CudaCheck(cudaMemcpyAsync(&count, counter, sizeof(unsigned),
                                               cudaMemcpyDeviceToHost, stream),
                               "read selected count", err) ||
                    !CudaCheck(cudaStreamSynchronize(stream), "q count synchronize", err))
                    return false;
            }
            const bool selected = capacity && count <= capacity;
            m_Direct = selected && m_Config.direct_sparse;
            const bool dense = !selected || m_Config.verify;
            if (!m_Direct || dense)
                m_HostQ.resize(total_cells);
            m_Count = selected ? count : 0;
            m_Transfer = nullptr;
            uint64_t transferred = capacity ? sizeof(unsigned) : 0;
            if (selected && count) {
                const size_t bytes = size_t(count) * sizeof(SelectedQ);
                transferred += bytes;
                if (bytes > m_PinnedBytes && bytes <= m_Config.pinned_budget_bytes) {
                    if (m_Pinned) cudaFreeHost(m_Pinned);
                    m_Pinned = nullptr;
                    m_PinnedBytes = 0;
                    const size_t want = std::min<uint64_t>(m_Config.pinned_budget_bytes,
                                                          std::max<size_t>(bytes*2, 1u<<20));
                    const auto rc = cudaMallocHost(reinterpret_cast<void **>(&m_Pinned), want);
                    if (rc == cudaSuccess)
                        m_PinnedBytes = want;
                    else if (rc == cudaErrorMemoryAllocation)
                        cudaGetLastError();
                    else
                        return CudaCheck(rc, "reserve pinned q buffer", err);
                }
                if (bytes <= m_PinnedBytes)
                    m_Transfer = m_Pinned;
                else {
                    m_Selected.resize(count);
                    m_Transfer = m_Selected.data();
                }
                if (!CudaCheck(cudaMemcpyAsync(m_Transfer, packed,
                                               size_t(count) * sizeof(SelectedQ),
                                               cudaMemcpyDeviceToHost, stream),
                               "copy selected q", err))
                    return false;
            }
            if (dense) {
                transferred += total_cells * sizeof(float);
                if (!CudaCheck(cudaMemcpyAsync(m_HostQ.data(), device_q, total_cells * sizeof(float),
                                               cudaMemcpyDeviceToHost, stream),
                               "copy q", err))
                    return false;
            }
            if (m_Config.debug_dump_fb) {
                m_HostZ.resize(n);
                transferred += n * sizeof(float);
                if (!CudaCheck(cudaMemcpyAsync(m_HostZ.data(), d_z, sizeof(float) * n,
                                               cudaMemcpyDeviceToHost, stream),
                               "copy Z", err))
                    return false;
            }
            if (!CudaCheck(cudaStreamSynchronize(stream), "q transfer synchronize", err))
                return false;
            scope.SetBytes(transferred);
            if (selected) {
                scope.SetNnz(count);
                // Omitted entries map to zero before EA. Never apply the
                // probability cutoff until after the host expf and EA.
                if (dense) {
                    std::vector<float> restored(total_cells, hmm.log_zero);
                    for (unsigned j = 0; j < count; ++j) {
                        const auto &v = m_Transfer[j];
                        if (v.index >= total_cells) {
                            err = "invalid q index";
                            return false;
                        }
                        restored[v.index] = v.value;
                    }
                    for (size_t i = 0; i < total_cells; ++i) {
                        const float ref = m_HostQ[i] < hmm.min_sparse_score ? hmm.log_zero : m_HostQ[i];
                        if (memcmp(&ref, &restored[i], sizeof(float))) {
                            err = "selected q differs from dense q";
                            return false;
                        }
                    }
                } else if (!m_Direct) {
                    std::fill(m_HostQ.begin(), m_HostQ.end(), hmm.log_zero);
                    for (unsigned j = 0; j < count; ++j) {
                        const auto &v = m_Transfer[j];
                        if (v.index >= total_cells) {
                            err = "invalid q index";
                            return false;
                        }
                        m_HostQ[v.index] = v.value;
                    }
                }
            }
        }

        // Keep the raw device intermediates for debug dumps before the arena is
        // reused by the next batch.
        if (m_Config.debug_dump_fb && !CaptureDebugFromDevice(jobs, layout, err))
            return false;

        return true;
    }

    bool CaptureDebugFromDevice(const std::vector<PairJob> &jobs,
                                const std::vector<ArenaLayout> &layout,
                                std::string &err) {
        err.clear();
        const size_t n = jobs.size();
        m_DumpLenX.resize(n);
        m_DumpLenY.resize(n);
        m_DumpPairIndex.resize(n);
        m_DumpFwd.assign(n, std::vector<float>());
        m_DumpBwd.assign(n, std::vector<float>());
        m_DumpQ.assign(n, std::vector<float>());
        m_DumpZ.assign(n, std::vector<float>());

        cudaStream_t stream = m_Ctx.Stream();
        for (size_t k = 0; k < n; ++k) {
            const size_t cells = (size_t(jobs[k].len_x) + 1) * (size_t(jobs[k].len_y) + 1);
            m_DumpLenX[k] = jobs[k].len_x;
            m_DumpLenY[k] = jobs[k].len_y;
            m_DumpPairIndex[k] = jobs[k].pair_index;
            m_DumpFwd[k].resize(5 * cells);
            m_DumpBwd[k].resize(5 * cells);
            const size_t qcells = size_t(jobs[k].len_x) * size_t(jobs[k].len_y);
            m_DumpQ[k].assign(m_HostQ.begin() + m_HostQOffsets[k],
                              m_HostQ.begin() + m_HostQOffsets[k] + qcells);
            m_DumpZ[k].assign(1, m_HostZ[k]);
            if (m_LastFloatBase == nullptr) {
                err = "debug dump requested but the float region was not recorded";
                return false;
            }
            if (!CudaCheck(cudaMemcpyAsync(m_DumpFwd[k].data(),
                                           m_LastFloatBase + layout[k].fwd_off,
                                           sizeof(float) * 5 * cells,
                                           cudaMemcpyDeviceToHost, stream),
                           "copy F to host", err))
                return false;
            if (!CudaCheck(cudaMemcpyAsync(m_DumpBwd[k].data(),
                                           m_LastFloatBase + layout[k].bwd_off,
                                           sizeof(float) * 5 * cells,
                                           cudaMemcpyDeviceToHost, stream),
                           "copy B to host", err))
                return false;
        }
        if (!CudaCheck(cudaStreamSynchronize(stream), "debug dump synchronize", err))
            return false;
        m_LastDumpValid = true;
        return true;
    }

    static bool WriteFloatFile(const std::string &dir, const char *what,
                               const char *suffix, const std::vector<float> &values,
                               std::string &err) {
        std::string path = dir + "/" + what + suffix + ".bin";
        FILE *f = fopen(path.c_str(), "wb");
        if (f == nullptr) {
            err = "cannot create " + path;
            return false;
        }
        const size_t written = fwrite(values.data(), sizeof(float), values.size(), f);
        fclose(f);
        if (written != values.size()) {
            err = "short write to " + path;
            return false;
        }
        return true;
    }

    BackendConfig m_Config;
    CudaContext m_Ctx;
    uint64_t m_FreeBytes = 0;
    uint64_t m_TotalBytes = 0;
    std::string m_DeviceName;

    bool m_Direct = false;
    bool m_Resident = false;
    const SequencePool *m_Pool = nullptr;
    const HmmSnapshot *m_Model = nullptr;
    SelectedQ *m_Pinned = nullptr;
    size_t m_PinnedBytes = 0;
    SelectedQ *m_Transfer = nullptr;
    unsigned m_Count = 0;
    std::vector<SelectedQ> m_Selected;
    std::vector<float> m_HostQ;
    std::vector<size_t> m_HostQOffsets;
    std::vector<float> m_HostZ;
    float *m_LastFloatBase = nullptr;

    bool m_LastDumpValid;
    std::vector<uint32_t> m_DumpLenX, m_DumpLenY, m_DumpPairIndex;
    std::vector<std::vector<float> > m_DumpFwd, m_DumpBwd, m_DumpQ, m_DumpZ;
};

} // namespace

std::unique_ptr<PairBackend> CreateCudaPairBackend(const BackendConfig &config,
                                                   std::string &err) {
    err.clear();
    std::unique_ptr<CudaPairBackend> backend(new CudaPairBackend(config));
    if (!backend->Init(err))
        return std::unique_ptr<PairBackend>();
    return std::unique_ptr<PairBackend>(backend.release());
}

} // namespace muscle_gpu
