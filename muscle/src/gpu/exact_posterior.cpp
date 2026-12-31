#include "gpu/exact_posterior.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include "muscle.h"

namespace muscle_gpu {

void SparsePosterior::Store(MySparseMx &mx, uint32_t lx, uint32_t ly) const {
    static_assert(sizeof(Entry) == 8 && offsetof(Entry, col) == 4, "CSR layout");
    asserta(offsets.size() == size_t(lx) + 1 && offsets.back() == entries.size());
    // The legacy allocator uses global accounting shared by all workers.
#pragma omp critical(muscle_sparse_allocation)
    {
        mx.AllocLX(lx);
        mx.AllocVec(uint32_t(entries.size()));
    }
    mx.m_LX = lx;
    mx.m_LY = ly;
    mx.m_VecSize = uint32_t(entries.size());
    memcpy(mx.m_Offsets, offsets.data(), offsets.size() * sizeof(uint32_t));
    if (!entries.empty())
        memcpy(mx.m_ValueVec, entries.data(), entries.size() * sizeof(Entry));
}

SelectedView::SelectedView(const SelectedQ *values, uint32_t size, size_t cells)
    : data(values), count(size), first((cells + 31) / 32, UINT32_MAX) {
    for (uint32_t t = 0; t < count;) {
        const uint32_t group = data[t].index >> 5;
        asserta(group < first.size() && first[group] == UINT32_MAX);
        first[group] = t++;
        while (t < count && (data[t].index >> 5) == group)
            ++t;
    }
}

void PosteriorWorkspace::Begin(uint32_t ly, SparsePosterior &out) {
    tree.assign(size_t(ly) + 1, 0.0f);
    row.clear();
    out.entries.clear();
    out.offsets.assign(1, 0);
}

inline float PosteriorWorkspace::Prefix(uint32_t end) const {
    float best = 0;
    for (; end; end &= end - 1)
        best = std::max(best, tree[end]);
    return best;
}

// With zero gap costs a zero diagonal cannot improve either prefix.
// Prefix(j) equals dense D(i-1,j) before processing zero-based row i.
// Visit cols in descending order so a new score never feeds its own row.
// Each candidate still performs exactly the original single FP32 addition.
inline void PosteriorWorkspace::Flush(uint32_t rows, SparsePosterior &out) {
    if (out.offsets.size() > rows)
        return;
    for (auto it = row.rbegin(); it != row.rend(); ++it) {
        const float score = Prefix(it->col) + it->value;
        for (uint32_t p = it->col + 1; p < tree.size(); p += p & -p) {
            if (tree[p] >= score)
                break; // all Fenwick ancestors already contain this prefix
            tree[p] = score;
        }
    }
    // EA uses every probability passing the LOG cutoff, including those
    // rounding just below the separate CSR threshold.
    for (const auto &e : row)
        if (e.value >= MIN_SPARSE_PROB)
            out.entries.push_back(e);
    row.clear();
    out.offsets.resize(size_t(rows) + 1, uint32_t(out.entries.size()));
}

inline void PosteriorWorkspace::Add(uint32_t i, uint32_t j, float q, SparsePosterior &out) {
    Flush(i, out);
    const float p = q >= LOG_ONE ? 1.0f : expf(q);
    asserta(p >= 0.0f && p <= 1.0f);
    row.push_back({p, j});
}

float PosteriorWorkspace::Finish(uint32_t lx, uint32_t ly, SparsePosterior &out) {
    Flush(lx, out);
    return Prefix(ly) / float(std::min(lx, ly));
}

float PosteriorWorkspace::FromDiagonals(const float *q, const size_t *base,
                                           uint32_t lx, uint32_t ly, SparsePosterior &out) {
    Begin(ly, out);
    for (uint32_t i=1; i<=lx; ++i) {
        for (uint32_t j=1; j<=ly; ++j) {
            const float v = q[base[i+j]+i];
            if (!(v < MIN_SPARSE_SCORE)) Add(i-1, j-1, v, out);
        }
    }
    return Finish(lx, ly, out);
}

float PosteriorWorkspace::FromPlanes(const float *fwd, const float *bwd, float z,
                                     uint32_t lx, uint32_t ly, SparsePosterior &out) {
    Begin(ly, out);
    for (uint32_t i = 0; i < lx; ++i) {
        size_t k = HMMSTATE_COUNT * ((size_t(i) + 1) * (ly + 1) + 1);
        for (uint32_t j = 0; j < ly; ++j, k += HMMSTATE_COUNT) {
            const float q = fwd[k] + bwd[k] - z;
            if (!(q < MIN_SPARSE_SCORE))
                Add(i, j, q, out);
        }
    }
    return Finish(lx, ly, out);
}

float PosteriorWorkspace::FromSelected(const SelectedView &view, size_t base,
                                       uint32_t lx, uint32_t ly, SparsePosterior &out) {
    Begin(ly, out);
    const size_t end = base + size_t(lx) * ly;
    for (size_t group = base / 32; group < (end + 31) / 32; ++group) {
        for (uint32_t t = view.first[group]; t < view.count; ++t) {
            const auto &item = view.data[t];
            if ((item.index >> 5) != group || item.index >= end)
                break;
            if (item.index < base) continue; // two jobs can share a warp
            const uint32_t k = uint32_t(item.index - base);
            Add(k / ly, k % ly, item.value, out);
        }
    }
    return Finish(lx, ly, out);
}
} // namespace muscle_gpu
