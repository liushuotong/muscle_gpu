#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

struct DiagonalPair {
    std::vector<float> states, match, ex, ey;
    std::vector<int> xindex, yindex;
    std::vector<std::size_t> base;
    void Compute(const unsigned char *x, unsigned m, const unsigned char *y, unsigned n);
};

class MPCFlat;
void VectorConsistencyForY(MPCFlat &msa, unsigned y);
