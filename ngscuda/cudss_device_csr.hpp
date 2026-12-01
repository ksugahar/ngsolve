#ifndef FILE_CUDSS_DEVICE_CSR
#define FILE_CUDSS_DEVICE_CSR

namespace ngla
{
  // All pointers refer to the current CUDA device for the duration of the call.
  void SolveAssembledDeviceCsr (int n, int nnz, const int * rows, const int * cols,
                                const double * values, const double * rhs, double * solution);
}

#endif
