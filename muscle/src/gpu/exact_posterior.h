#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

class MySparseMx;

namespace muscle_gpu {
// Shared by the CPU pair loop and the CUDA host consumer. Columns are
// zero-based, offsets include a sentinel. No dense probability plane.
struct SparsePosterior {
    struct Entry { float value; uint32_t col; };
    std::vector<uint32_t> offsets;
    std::vector<Entry> entries;
    void Store(MySparseMx &mx, uint32_t lx, uint32_t ly) const;
};

struct SelectedQ { uint32_t index; float value; };

// SelectQ reserves one consecutive range per nonempty 32-cell warp.
// Warps may arrive in any order, lanes within a warp are ordered.
struct SelectedView {
    const SelectedQ *data;
    uint32_t count;
    std::vector<uint32_t> first;
    SelectedView(const SelectedQ *values, uint32_t size, size_t cells);
};

struct PosteriorWorkspace {
    std::vector<float> tree;
    std::vector<SparsePosterior::Entry> row;
    float FromDiagonals(const float *q, const size_t *base,
                        uint32_t lx, uint32_t ly, SparsePosterior &out);
    float FromPlanes(const float *fwd, const float *bwd, float z,
                     uint32_t lx, uint32_t ly, SparsePosterior &out);
    float FromSelected(const SelectedView &view, size_t base,
                       uint32_t lx, uint32_t ly, SparsePosterior &out);
private:
    void Begin(uint32_t ly, SparsePosterior &out);
    void Add(uint32_t i, uint32_t j, float q, SparsePosterior &out);
    void Flush(uint32_t rows, SparsePosterior &out);
    float Finish(uint32_t lx, uint32_t ly, SparsePosterior &out);
    float Prefix(uint32_t end) const;
};
} // namespace muscle_gpu
