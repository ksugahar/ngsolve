#ifndef FILE_CUDSS_DEVICE_CSR
#define FILE_CUDSS_DEVICE_CSR

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace ngla
{
  // All pointers refer to the current CUDA device for the duration of the call.
  void SolveAssembledDeviceCsr (std::int64_t n, std::int64_t nnz, const std::int64_t * rows, const std::int64_t * cols,
                                const double * values, const double * rhs, double * solution,
                                std::vector<std::pair<std::string, double>> & timings);
}

#endif
