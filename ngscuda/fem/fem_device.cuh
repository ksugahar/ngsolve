#pragma once
// Device primitives of the FEM route: owned arrays, the byte ledger, sorted
// triple plans and CSR algebra. No MATLAB, Python or NGSolve types, no x86
// intrinsics or MKL: this compiles for sm_75/sm_80 with MSVC and sm_100 with g++.
// Everything that crosses to or from the host goes through the ledger.
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_run_length_encode.cuh>
#include <cub/device/device_scan.cuh>
#include <cuda_runtime.h>
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ngs_cuda::fem {

using SparseIndex = std::int64_t;
constexpr int TH = 256;
inline int blocks_of(SparseIndex n) {
    const auto blocks = std::max<SparseIndex>(1, n / TH + (n % TH != 0));
    if (blocks > INT_MAX) throw std::runtime_error("CUDA launch exceeds the grid capacity");
    return int(blocks);
}
__device__ inline SparseIndex sparse_thread() {
    return SparseIndex(blockIdx.x) * blockDim.x + threadIdx.x;
}

inline void ck(cudaError_t status, const char* where) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(where) + ": " + cudaGetErrorString(status));
}
inline void ck_kernels(const char* where) { ck(cudaGetLastError(), where); }
inline int device_processors() {
    int gpu = 0;
    ck(cudaGetDevice(&gpu), "device query");
    cudaDeviceProp properties;
    ck(cudaGetDeviceProperties(&properties, gpu), "device query");
    return std::max(properties.multiProcessorCount, 1);
}

struct DeviceMemory {
    size_t live = 0, peak = 0;
};
inline DeviceMemory& device_memory() { static DeviceMemory memory; return memory; }

// Every byte that crosses is recorded by payload and direction.
class Ledger {
public:
    void add(const std::string& payload, const char* direction, uint64_t bytes) {
        rows_[{payload, direction}] += bytes;
    }
    const std::map<std::pair<std::string, std::string>, uint64_t>& rows() const { return rows_; }
private:
    std::map<std::pair<std::string, std::string>, uint64_t> rows_;
};

// The same reserve as the other resident device routes.
inline void check_reserve(size_t bytes, const char* name) {
    size_t available = 0, total = 0;
    ck(cudaMemGetInfo(&available, &total), "cudaMemGetInfo");
    const size_t reserve = std::max<size_t>(2ULL << 30, total / 5);
    if (available <= reserve || bytes > available - reserve)
        throw std::runtime_error(std::string("device memory budget exceeded by ") + name + ": requested "
            + std::to_string(bytes) + " bytes, free " + std::to_string(available) + ", reserve " + std::to_string(reserve));
}

template <class T> class Dev {
public:
    Dev() = default;
    Dev(size_t count, const char* name) { allocate(count, name); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    Dev(Dev&& other) noexcept : p(other.p), n(other.n) { other.p = nullptr; other.n = 0; }
    Dev& operator=(Dev&& other) noexcept {
        if (this != &other) { release(); p = other.p; n = other.n; other.p = nullptr; other.n = 0; }
        return *this;
    }
    ~Dev() { release(); }
    void allocate(size_t count, const char* name) {
        release();
        if (count > std::numeric_limits<size_t>::max() / sizeof(T))
            throw std::runtime_error(std::string(name) + ": device byte count overflow");
        const size_t bytes = std::max<size_t>(count, 1) * sizeof(T);
        check_reserve(bytes, name);
        ck(cudaMalloc(&p, bytes), name);
        n = count;
        auto& memory = device_memory();
        memory.live += bytes;
        memory.peak = std::max(memory.peak, memory.live);
    }
    void release() noexcept {
        if (p) {
            cudaFree(p);
            device_memory().live -= std::max<size_t>(n, 1) * sizeof(T);
        }
        p = nullptr;
        n = 0;
    }
    void zero() { ck(cudaMemset(p, 0, std::max<size_t>(n, 1) * sizeof(T)), "cudaMemset"); }
    T* p = nullptr;
    size_t n = 0;
};

template <class T> Dev<T> upload(Ledger& ledger, const char* payload, const T* host, size_t count) {
    Dev<T> result(count, payload);
    if (count) ck(cudaMemcpy(result.p, host, count * sizeof(T), cudaMemcpyHostToDevice), payload);
    ledger.add(payload, "H2D", count * sizeof(T));
    return result;
}
template <class T> void download(Ledger& ledger, const char* payload, const T* device, T* host, size_t count) {
    if (count) ck(cudaMemcpy(host, device, count * sizeof(T), cudaMemcpyDeviceToHost), payload);
    ledger.add(payload, "D2H", count * sizeof(T));
}
// One control scalar for host-side flow, never a matrix entry.
template <class T> T read_scalar(Ledger& ledger, const T* device) {
    T value{};
    ck_kernels("control scalar");
    ck(cudaMemcpy(&value, device, sizeof(T), cudaMemcpyDeviceToHost), "control scalar");
    ledger.add("scalar.control", "D2H", sizeof(T));
    return value;
}
inline void check_flag(Ledger& ledger, const Dev<int>& flag, const char* message) {
    if (read_scalar(ledger, flag.p)) throw std::runtime_error(message);
}

inline int bits_for(long long values) {
    int bits = 1;
    while ((1LL << bits) < values) ++bits;
    return bits;
}

template <class Count>
__global__ void k_widen(SparseIndex n, const Count* counts, SparseIndex* out) {
    const auto i = sparse_thread();
    if (i <= n) out[i] = i == n ? 0 : counts[i];
}

// Only the total crosses to the host, as a control scalar.
template <class Count>
inline SparseIndex rowptr_from_counts(Ledger& ledger, const Count* counts, SparseIndex n,
                                      Dev<SparseIndex>& rowptr, const char* name) {
    Dev<SparseIndex> wide(size_t(n) + 1, name);
    rowptr.allocate(size_t(n) + 1, name);
    k_widen<<<blocks_of(n + 1), TH>>>(n, counts, wide.p);
    size_t bytes = 0;
    ck(cub::DeviceScan::ExclusiveSum(nullptr, bytes, wide.p, rowptr.p, n + 1), name);
    Dev<unsigned char> scratch(bytes, name);
    ck(cub::DeviceScan::ExclusiveSum(scratch.p, bytes, wide.p, rowptr.p, n + 1), name);
    const auto total = read_scalar(ledger, rowptr.p + n);
    if (total < 0)
        throw std::runtime_error(std::string(name) + ": negative sparse offset total");
    return total;
}

__global__ void k_iota(SparseIndex n, SparseIndex* out) {
    const auto i = sparse_thread();
    if (i < n) out[i] = i;
}
__global__ void k_decode_keys(SparseIndex nu, int colbits, const uint64_t* keys, int* counts, SparseIndex* columns) {
    const auto u = sparse_thread();
    if (u >= nu) return;
    atomicAdd(counts + (keys[u] >> colbits), 1);
    columns[u] = SparseIndex(keys[u] & ((uint64_t(1) << colbits) - 1));
}

__global__ void k_run_heads(SparseIndex n, const uint64_t* keys, SparseIndex* heads) {
    const auto i = sparse_thread();
    if (i <= n) heads[i] = i < n && (i == 0 || keys[i] != keys[i - 1]);
}
__global__ void k_extract_runs(SparseIndex n, const uint64_t* keys, const SparseIndex* ordinals,
                               uint64_t* unique, SparseIndex* starts) {
    const auto i = sparse_thread();
    if (i == n) starts[ordinals[n]] = n;
    if (i >= n || (i != 0 && keys[i] == keys[i - 1])) return;
    unique[ordinals[i]] = keys[i];
    starts[ordinals[i]] = i;
}

// CUDA 12.8's run-length primitive takes int items. For larger arrays use the
// 64-bit scan API to number the starts of equal-key runs.
inline SparseIndex collect_runs(Ledger& ledger, const uint64_t* sorted, SparseIndex n,
                                Dev<uint64_t>& unique, Dev<SparseIndex>& starts, const char* name) {
    size_t bytes = 0;
    if (n <= INT_MAX - TH) {
        unique.allocate(n, name);
        Dev<int> runs(n, name), count(1, name);
        ck(cub::DeviceRunLengthEncode::Encode(nullptr, bytes, sorted, unique.p, runs.p, count.p, int(n)), name);
        {
            Dev<unsigned char> scratch(bytes, name);
            ck(cub::DeviceRunLengthEncode::Encode(scratch.p, bytes, sorted, unique.p, runs.p, count.p, int(n)), name);
        }
        const auto nnz = read_scalar(ledger, count.p);
        if (rowptr_from_counts(ledger, runs.p, nnz, starts, name) != n)
            throw std::runtime_error(std::string(name) + ": run lengths do not cover the triples");
        return nnz;
    }
    Dev<SparseIndex> heads(size_t(n) + 1, name), ordinals(size_t(n) + 1, name);
    k_run_heads<<<blocks_of(n + 1), TH>>>(n, sorted, heads.p);
    ck(cub::DeviceScan::ExclusiveSum(nullptr, bytes, heads.p, ordinals.p, n + 1), name);
    {
        Dev<unsigned char> scratch(bytes, name);
        ck(cub::DeviceScan::ExclusiveSum(scratch.p, bytes, heads.p, ordinals.p, n + 1), name);
    }
    heads.release();
    const auto nnz = read_scalar(ledger, ordinals.p + n);
    unique.allocate(nnz, name);
    starts.allocate(size_t(nnz) + 1, name);
    k_extract_runs<<<blocks_of(n + 1), TH>>>(n, sorted, ordinals.p, unique.p, starts.p);
    ck_kernels(name);
    return nnz;
}

// Triples sorted by (row, column). order[k] names the source slot of sorted
// entry k; slots starts[u]..starts[u+1] of order sum into nonzero u. The row
// and column come from the key, so the pattern is built on the device only.
struct Plan {
    int rows = 0, cols = 0;
    SparseIndex triples = 0, nnz = 0;
    Dev<SparseIndex> order, starts, rowptr, columns;
};
inline Plan make_plan(Ledger& ledger, Dev<uint64_t>& keys, SparseIndex triples, int rows, int cols, const char* name) {
    Plan plan;
    plan.rows = rows; plan.cols = cols; plan.triples = triples;
    const int colbits = bits_for(cols), totalbits = colbits + bits_for(rows);
    if (totalbits > 62) throw std::runtime_error(std::string(name) + ": key width exceeded");
    Dev<SparseIndex> index(triples, name);
    plan.order.allocate(triples, name);
    Dev<uint64_t> sorted(triples, name);
    k_iota<<<blocks_of(triples), TH>>>(triples, index.p);
    size_t bytes = 0;
    ck(cub::DeviceRadixSort::SortPairs(nullptr, bytes, keys.p, sorted.p, index.p, plan.order.p, triples, 0, totalbits), name);
    {
        Dev<unsigned char> scratch(bytes, name);
        ck(cub::DeviceRadixSort::SortPairs(scratch.p, bytes, keys.p, sorted.p, index.p, plan.order.p, triples, 0, totalbits), name);
    }
    index.release();
    Dev<uint64_t> unique;
    plan.nnz = collect_runs(ledger, sorted.p, triples, unique, plan.starts, name);
    Dev<int> rowcount(rows, name);
    rowcount.zero();
    plan.columns.allocate(plan.nnz, name);
    k_decode_keys<<<blocks_of(plan.nnz), TH>>>(plan.nnz, colbits, unique.p, rowcount.p, plan.columns.p);
    const auto check = rowptr_from_counts(ledger, rowcount.p, rows, plan.rowptr, name);
    if (check != plan.nnz) throw std::runtime_error(std::string(name) + ": row counts do not cover the pattern");
    ck_kernels(name);
    return plan;
}

template <class S>
__global__ void k_reduce(SparseIndex nnz, const SparseIndex* starts, const SparseIndex* order, const S* source, S* out) {
    const auto u = sparse_thread();
    if (u >= nnz) return;
    S sum = source[order[starts[u]]];
    for (auto k = starts[u] + 1; k < starts[u + 1]; ++k) sum += source[order[k]];
    out[u] = sum;
}
template <class S> void reduce(const Plan& plan, const S* source, S* out) {
    k_reduce<S><<<blocks_of(plan.nnz), TH>>>(plan.nnz, plan.starts.p, plan.order.p, source, out);
}

struct CsrView {
    int n = 0, m = 0;
    const SparseIndex* rowptr = nullptr;
    const SparseIndex* columns = nullptr;
    const double* values = nullptr;
};
struct Csr {
    int n = 0, m = 0;
    SparseIndex nnz = 0;
    Dev<SparseIndex> rowptr, columns;
    Dev<double> values;
    CsrView view() const { return CsrView{n, m, rowptr.p, columns.p, values.p}; }
};

// Shared AMS/AMG primitives (multiply, relax, residual, mask, dense action).
#include "../ams_amg_kernels.cuh"

__global__ void k_row_of_entry(int n, const SparseIndex* rowptr, SparseIndex* rowof) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    for (auto k = rowptr[i]; k < rowptr[i + 1]; ++k) rowof[k] = i;
}
__global__ void k_count_columns(SparseIndex nnz, const SparseIndex* columns, int* counts) {
    const auto k = sparse_thread();
    if (k < nnz) atomicAdd(counts + columns[k], 1);
}
__global__ void k_permute_index(SparseIndex count, const SparseIndex* order, const SparseIndex* source, SparseIndex* out) {
    const auto k = sparse_thread();
    if (k < count) out[k] = source[order[k]];
}
__global__ void k_permute_double(SparseIndex count, const SparseIndex* order, const double* source, double* out) {
    const auto k = sparse_thread();
    if (k < count) out[k] = source[order[k]];
}

// Stable sort by column keeps each transposed row ordered.
struct TransposeMap {
    Dev<SparseIndex> order, rowptr, columns;
    SparseIndex nnz = 0;
};
inline TransposeMap transpose_map(Ledger& ledger, int n, int m, SparseIndex nnz, const SparseIndex* rowptr, const SparseIndex* columns, const char* name) {
    TransposeMap map;
    map.nnz = nnz;
    Dev<SparseIndex> keys(nnz, name), sortedkeys(nnz, name), index(nnz, name), rowof(nnz, name);
    Dev<int> counts(m, name);
    map.order.allocate(nnz, name);
    k_iota<<<blocks_of(nnz), TH>>>(nnz, index.p);
    k_row_of_entry<<<blocks_of(n), TH>>>(n, rowptr, rowof.p);
    ck(cudaMemcpy(keys.p, columns, size_t(nnz) * sizeof(SparseIndex), cudaMemcpyDeviceToDevice), name);
    size_t bytes = 0;
    const int bits = bits_for(m);
    ck(cub::DeviceRadixSort::SortPairs(nullptr, bytes, keys.p, sortedkeys.p, index.p, map.order.p, nnz, 0, bits), name);
    {
        Dev<unsigned char> scratch(bytes, name);
        ck(cub::DeviceRadixSort::SortPairs(scratch.p, bytes, keys.p, sortedkeys.p, index.p, map.order.p, nnz, 0, bits), name);
    }
    counts.zero();
    k_count_columns<<<blocks_of(nnz), TH>>>(nnz, columns, counts.p);
    const auto total = rowptr_from_counts(ledger, counts.p, m, map.rowptr, name);
    if (total != nnz) throw std::runtime_error(std::string(name) + ": transpose lost entries");
    map.columns.allocate(nnz, name);
    k_permute_index<<<blocks_of(nnz), TH>>>(nnz, map.order.p, rowof.p, map.columns.p);
    ck_kernels(name);
    return map;
}
inline Csr transpose(Ledger& ledger, const CsrView& a, SparseIndex nnz, const char* name) {
    TransposeMap map = transpose_map(ledger, a.n, a.m, nnz, a.rowptr, a.columns, name);
    Csr t;
    t.n = a.m; t.m = a.n; t.nnz = nnz;
    t.values.allocate(nnz, name);
    k_permute_double<<<blocks_of(nnz), TH>>>(nnz, map.order.p, a.values, t.values.p);
    t.rowptr = std::move(map.rowptr);
    t.columns = std::move(map.columns);
    ck_kernels(name);
    return t;
}

// Expand-sort-compress product on the device. An exact zero of A contributes
// nothing, so identity rows of a constrained operator stay decoupled.
__global__ void k_product_counts(int n, const SparseIndex* arp, const SparseIndex* aci, const double* av, const SparseIndex* brp, SparseIndex* counts) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    SparseIndex total = 0;
    for (auto k = arp[i]; k < arp[i + 1]; ++k)
        if (av[k] != 0.) total += brp[aci[k] + 1] - brp[aci[k]];
    counts[i] = total;
}
__global__ void k_product_expand(int n, int colbits, const SparseIndex* offsets, const SparseIndex* arp, const SparseIndex* aci, const double* av,
                                 const SparseIndex* brp, const SparseIndex* bci, const double* bv, uint64_t* keys, double* values) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    auto position = offsets[i];
    for (auto k = arp[i]; k < arp[i + 1]; ++k) {
        const double a = av[k];
        if (a == 0.) continue;
        for (auto l = brp[aci[k]]; l < brp[aci[k] + 1]; ++l, ++position) {
            keys[position] = (uint64_t(i) << colbits) | uint64_t(bci[l]);
            values[position] = a * bv[l];
        }
    }
}
__global__ void k_segment_sum(SparseIndex nnz, const SparseIndex* starts, const double* values, double* out) {
    const auto u = sparse_thread();
    if (u >= nnz) return;
    double sum = 0;
    for (auto k = starts[u]; k < starts[u + 1]; ++k) sum += values[k];
    out[u] = sum;
}
inline Csr multiply_csr(Ledger& ledger, const CsrView& a, const CsrView& b, const char* name) {
    if (a.m != b.n) throw std::runtime_error(std::string(name) + ": product dimensions disagree");
    Dev<SparseIndex> counts(a.n, name), offsets;
    k_product_counts<<<blocks_of(a.n), TH>>>(a.n, a.rowptr, a.columns, a.values, b.rowptr, counts.p);
    const auto triples = rowptr_from_counts(ledger, counts.p, a.n, offsets, name);
    counts.release();
    const int colbits = bits_for(b.m), totalbits = colbits + bits_for(a.n);
    Dev<uint64_t> keys(triples, name), sortedkeys(triples, name);
    Dev<double> values(triples, name), sortedvalues(triples, name);
    k_product_expand<<<blocks_of(a.n), TH>>>(a.n, colbits, offsets.p, a.rowptr, a.columns, a.values,
                                             b.rowptr, b.columns, b.values, keys.p, values.p);
    offsets.release();
    size_t bytes = 0;
    ck(cub::DeviceRadixSort::SortPairs(nullptr, bytes, keys.p, sortedkeys.p, values.p, sortedvalues.p, triples, 0, totalbits), name);
    {
        Dev<unsigned char> scratch(bytes, name);
        ck(cub::DeviceRadixSort::SortPairs(scratch.p, bytes, keys.p, sortedkeys.p, values.p, sortedvalues.p, triples, 0, totalbits), name);
    }
    keys.release(); values.release();
    Dev<uint64_t> unique;
    Dev<SparseIndex> starts;
    const auto nnz = collect_runs(ledger, sortedkeys.p, triples, unique, starts, name);
    sortedkeys.release();
    Csr c;
    c.n = a.n; c.m = b.m; c.nnz = nnz;
    c.values.allocate(nnz, name);
    c.columns.allocate(nnz, name);
    k_segment_sum<<<blocks_of(nnz), TH>>>(nnz, starts.p, sortedvalues.p, c.values.p);
    Dev<int> rowcount(a.n, name);
    rowcount.zero();
    k_decode_keys<<<blocks_of(nnz), TH>>>(nnz, colbits, unique.p, rowcount.p, c.columns.p);
    const auto check = rowptr_from_counts(ledger, rowcount.p, a.n, c.rowptr, name);
    if (check != nnz) throw std::runtime_error(std::string(name) + ": product rows lost entries");
    ck_kernels(name);
    return c;
}

// Row-wise operations used by every route.
__global__ void k_axpy(int n, double alpha, const double* x, double* y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += alpha * x[i];
}
__global__ void k_xpay(int n, double alpha, const double* x, double* y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = x[i] + alpha * y[i];
}
__global__ void k_verify_finite(int n, const double* a, int* flag) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && !isfinite(a[i])) atomicExch(flag, 1);
}
__global__ void k_l1_norms(int n, const SparseIndex* rowptr, const double* values, double* l1) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double sum = 0;
    for (auto k = rowptr[i]; k < rowptr[i + 1]; ++k) sum += fabs(values[k]);
    l1[i] = sum > 0 ? sum : 1.;
}
// Identity rows on constrained DOFs, with the constrained columns removed.
__global__ void k_constrain_values(int n, const SparseIndex* rowptr, const SparseIndex* columns, const int* free_dofs, const double* in, double* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    for (auto k = rowptr[i]; k < rowptr[i + 1]; ++k) {
        const auto j = columns[k];
        out[k] = free_dofs[i] ? (free_dofs[j] ? in[k] : 0.) : (i == j ? 1. : 0.);
    }
}

}  // namespace ngs_cuda::fem
