#include "gpu/batch_scheduler.h"

#include <algorithm>

namespace muscle_gpu {

uint32_t LengthBin(uint32_t len) {
    uint32_t bin = 0;
    while ((uint64_t(1) << bin) < uint64_t(len) && bin < 63)
        ++bin;
    return bin;
}

void PlanPairBatches(const std::vector<PairJob> &jobs, uint64_t budget_bytes,
                     uint32_t max_jobs_per_batch, std::vector<PairBatch> &batches,
                     std::vector<uint32_t> &oversize,
                     bool compact) {
    batches.clear();
    oversize.clear();
    if (jobs.empty())
        return;

    // ceil(log2(uint32)) is in [0,32]. The dispatcher already enumerates
    // pairs in order. Keep the original secondary order for arbitrary callers.
    std::vector<uint32_t> order(jobs.size());
    bool sorted = true;
    for (size_t i = 0; i < jobs.size(); ++i) {
        order[i] = uint32_t(i);
        if (i && jobs[i-1].pair_index > jobs[i].pair_index) sorted = false;
    }
    if (!sorted)
        std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            return jobs[a].pair_index < jobs[b].pair_index;
        });
    size_t counts[33 * 33] = {};
    std::vector<uint16_t> bins(jobs.size());
    for (size_t i = 0; i < jobs.size(); ++i) {
        bins[i] = uint16_t(33 * LengthBin(jobs[i].len_x) + LengthBin(jobs[i].len_y));
        ++counts[bins[i]];
    }
    size_t start = 0;
    for (size_t &n : counts) {
        const size_t size = n;
        n = start;
        start += size;
    }
    std::vector<uint32_t> by_bin(jobs.size());
    for (auto i : order) by_bin[counts[bins[i]]++] = i;

    // Compact batches have a dense host fallback when sparse selection
    // overflows. Bound its working set independently of the VRAM limit.
    // A single large pair can still use the full device budget.
    const uint64_t target = compact ? std::min<uint64_t>(budget_bytes, 64ull << 20)
                                    : budget_bytes;
    PairBatch current;
    for (const uint32_t job_index : by_bin) {
        const PairJob &job = jobs[job_index];
        const uint64_t pair_bytes = EstimatePairWorkspaceBytes(job.len_x, job.len_y, compact);
        if (pair_bytes > budget_bytes) {
            oversize.push_back(job_index);
            continue;
        }
        if (!current.job_indices.empty() &&
            (current.device_bytes >= target || pair_bytes > target - current.device_bytes ||
             (max_jobs_per_batch != 0 &&
              current.job_indices.size() >= max_jobs_per_batch))) {
            batches.push_back(current);
            current = PairBatch();
        }
        current.job_indices.push_back(job_index);
        current.device_bytes += pair_bytes;
    }
    if (!current.job_indices.empty())
        batches.push_back(current);
}

} // namespace muscle_gpu
