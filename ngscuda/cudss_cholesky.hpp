#ifndef FILE_CUDSS_CHOLESKY_HPP
#define FILE_CUDSS_CHOLESKY_HPP

#include <string>
#include "cuda_api.hpp"

namespace ngla
{
  NGS_CUDA_API std::string LoadCuDSS (const std::string & abs_path, int major, int minor, int patch);
}

#endif
