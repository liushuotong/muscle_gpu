#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace muscle_gpu {
struct SparsePairView {
    uint32_t x, y, lx, ly;
    const uint32_t *rows;
    const unsigned char *values;
};
// Resource limits leave all CPU matrices untouched. Execution failures
// must stop the run instead of silently changing the backend.
enum class ConsistencyResult { Completed, Fallback, Failed };
ConsistencyResult DeviceConsistency(const std::vector<SparsePairView> &pairs, unsigned n,
                                    unsigned rounds, int device, uint64_t budget,
                                    std::vector<float> &output, std::string &why);
} // namespace muscle_gpu
