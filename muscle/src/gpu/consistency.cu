#include "gpu/consistency.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstring>
#include <limits>

namespace muscle_gpu {
namespace {
// A row is a residue of one protein. bounds[z*stride + residue]
// describes its sorted neighbors in sequence z. Edges [0, nnz) follow
// the host matrices and [nnz, 2*nnz) hold their transposes. Store global
// residue ids in both directed edges. Their column fields already give
// both endpoints, so the only extra per-edge index is the reverse slot.
using U = uint32_t;
struct Edge {
    float value;
    U col;
};
struct Block {
    U x, y, from_x, from_y, lx, ly, rows, first;
};
static_assert(sizeof(Edge) == 8, "MUSCLE sparse element layout");

// One independent transpose per pair. Build columns in increasing row order.
// The original CSR and the transpose refer to the same posterior values.
__global__ void makeIndex(const Block *blocks, U count, U stride, U nnz, const U *rows, Edge *edges,
                          uint2 *bounds, U *reverseSlot) {
    const U id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= count)
        return;
    const Block b = blocks[id];
    uint2 *xy = bounds + size_t(b.y) * stride + b.from_x;
    uint2 *yx = bounds + size_t(b.x) * stride + b.from_y;
    const U *row = rows + b.rows;
    const U last = b.first + row[b.lx];
    for (U p = b.first; p < last; ++p)
        ++yx[edges[p].col].y;
    U base = nnz + b.first;
    for (U j = 0; j < b.ly; ++j) {
        const U len = yx[j].y;
        yx[j] = make_uint2(base, base);
        base += len;
    }
    for (U i = 0; i < b.lx; ++i) {
        const U first = b.first + row[i];
        const U end = b.first + row[i + 1];
        xy[i] = make_uint2(first, end);
        for (U p = first; p < end; ++p) {
            const Edge e = edges[p];
            const U reverse = yx[e.col].y++;
            edges[reverse] = {e.value, b.from_x + i};
            edges[p].col = b.from_y + e.col;
            reverseSlot[p] = reverse;
        }
    }
}

// One writer per retained posterior. For each output coordinate, the CPU
// visits third sequences in increasing order and then increasing residue
// order. Sorted row intersection gives the same subsequence of products.
// Rows from a sequence to itself are empty. No parallel float reduction.
__global__ void relax(const U *reverseSlot, const uint2 *bounds, const Edge *edges, U n, U stride, U nnz,
                      float *scores) {
    const U p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= nnz)
        return;
    const U xRow = edges[reverseSlot[p]].col;
    const U yRow = edges[p].col;
    float sum = edges[p].value * 2.0f;
    for (U z = 0; z < n; ++z) {
        const uint2 a = bounds[size_t(z) * stride + xRow];
        const uint2 b = bounds[size_t(z) * stride + yRow];
        U i = a.x, j = b.x;
        while (i < a.y && j < b.y) {
            const Edge x = edges[i], y = edges[j];
            if (x.col == y.col)
                sum = __fadd_rn(sum, __fmul_rn(x.value, y.value));
            i += (x.col <= y.col);
            j += (y.col <= x.col);
        }
    }
    scores[p] = __fdiv_rn(sum, float(n));
}

__global__ void publish(const U *reverseSlot, Edge *edges, U nnz, const float *scores) {
    U p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < nnz) {
        const float v = scores[p];
        edges[p].value = v;
        edges[reverseSlot[p]].value = v;
    }
}
struct Buffer {
    void *ptr = nullptr;
    ~Buffer() {
        if (ptr)
            cudaFree(ptr);
    }
};
} // namespace

ConsistencyResult DeviceConsistency(const std::vector<SparsePairView> &pairs, unsigned n,
                                    unsigned rounds, int device, uint64_t budget,
                                    std::vector<float> &output, std::string &why) {
    using Result = ConsistencyResult;
    if (n < 3 || rounds == 0 || pairs.size() != uint64_t(n) * (n - 1) / 2) {
        why = "incomplete sequence-pair table";
        return Result::Failed;
    }
    std::vector<U> prefix(n + 1, 0);
    uint64_t nnz = 0, nr = 0;
    for (const auto &p : pairs) {
        prefix[p.x + 1] = p.lx;
        prefix[p.y + 1] = p.ly;
        nnz += p.rows[p.lx];
        nr += p.lx + 1;
    }
    const U limit = std::numeric_limits<U>::max();
    if (!nnz || nnz > limit / 2 || nr > limit) {
        why = "empty or oversized sparse graph";
        return Result::Fallback;
    }
    for (U k = 1; k <= n; ++k) {
        if (prefix[k] > limit - prefix[k - 1]) {
            why = "row index overflow";
            return Result::Fallback;
        }
        prefix[k] += prefix[k - 1];
    }
    const size_t stride = prefix[n];
    const size_t bs = pairs.size() * sizeof(Block), rs = nr * sizeof(U);
    const size_t es = nnz * sizeof(Edge), cs = nnz * sizeof(U), ts = n * stride * sizeof(uint2);
    const size_t total = bs + rs + es * 2 + cs + ts + nnz * sizeof(float) + 256;
    if (total > budget) {
        why = "sparse graph exceeds device budget";
        return Result::Fallback;
    }
    auto check = [&](cudaError_t rc) {
        if (rc == cudaSuccess)
            return true;
        why = cudaGetErrorString(rc);
        return false;
    };
    if (!check(cudaSetDevice(device)))
        return Result::Failed;
    Buffer buf;
    const auto status = cudaMalloc(&buf.ptr, total);
    if (status == cudaErrorMemoryAllocation) {
        why = cudaGetErrorString(status);
        cudaGetLastError();
        return Result::Fallback;
    }
    if (!check(status))
        return Result::Failed;
    char *a = static_cast<char *>(buf.ptr);
    auto take = [&](size_t bytes) {
        char *v = a;
        a += ((bytes + 15) / 16) * 16;
        return v;
    };
    auto dBlocks = reinterpret_cast<Block *>(take(bs));
    auto dRows = reinterpret_cast<U *>(take(rs));
    auto dEdges = reinterpret_cast<Edge *>(take(2 * es));
    auto dReverse = reinterpret_cast<U *>(take(cs));
    auto dBounds = reinterpret_cast<uint2 *>(take(ts));
    auto dOut = reinterpret_cast<float *>(take(nnz * sizeof(float)));
    std::vector<Block> blocks;
    blocks.reserve(pairs.size());
    std::vector<U> rows(nr);
    const size_t capacity = std::min<size_t>(nnz, 1 << 20);
    std::vector<Edge> chunk(capacity);
    U cursor = 0, offset = 0, used = 0;
    for (const auto &p : pairs) {
        blocks.push_back({p.x, p.y, prefix[p.x], prefix[p.y], p.lx, p.ly, cursor, offset});
        memcpy(rows.data() + cursor, p.rows, (size_t(p.lx) + 1) * sizeof(U));
        cursor += p.lx + 1;
        U size = p.rows[p.lx];
        for (U j = 0; j < size;) {
            const U amount = std::min<U>(size - j, U(capacity) - used);
            memcpy(chunk.data() + used, p.values + size_t(j) * 8, size_t(amount) * 8);
            j += amount;
            used += amount;
            offset += amount;
            if (used == capacity || offset == nnz) {
                if (!check(cudaMemcpy(dEdges + offset - used, chunk.data(), size_t(used) * 8,
                                      cudaMemcpyHostToDevice)))
                    return Result::Failed;
                used = 0;
            }
        }
    }
    if (!check(cudaMemcpy(dBlocks, blocks.data(), bs, cudaMemcpyHostToDevice)) ||
        !check(cudaMemcpy(dRows, rows.data(), rs, cudaMemcpyHostToDevice)) ||
        !check(cudaMemset(dBounds, 0, ts)))
        return Result::Failed;
    // All transfers above are synchronous. Release the row staging area
    // before allocating the final result. Kernels share the same stream.
    std::vector<U>().swap(rows);
    makeIndex<<<(pairs.size() + 127) / 128, 128>>>(dBlocks, U(pairs.size()), U(stride), U(nnz), dRows,
                                                   dEdges, dBounds, dReverse);
    if (!check(cudaGetLastError()))
        return Result::Failed;
    for (U iter = 0; iter < rounds; ++iter) {
        relax<<<(nnz + 127) / 128, 128>>>(dReverse, dBounds, dEdges, n, U(stride), U(nnz), dOut);
        if (!check(cudaGetLastError()))
            return Result::Failed;
        if (iter + 1 < rounds) {
            publish<<<(nnz + 127) / 128, 128>>>(dReverse, dEdges, U(nnz), dOut);
            if (!check(cudaGetLastError()))
                return Result::Failed;
        }
    }
    output.resize(nnz);
    if (!check(cudaMemcpy(output.data(), dOut, nnz * sizeof(float), cudaMemcpyDeviceToHost)))
        return Result::Failed;
    return Result::Completed;
}
} // namespace muscle_gpu
