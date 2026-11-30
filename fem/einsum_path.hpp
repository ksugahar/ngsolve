#pragma once

#include "coefficient.hpp"

namespace ngfem::tensor_internal
{
  using EinsumPath = std::vector<std::pair<std::vector<size_t>, std::string>>;
  using EinsumPathProvider = EinsumPath (*)(
      const std::string&, const ngcore::Array<std::shared_ptr<CoefficientFunction>>&);
  NGS_DLL_HEADER void SetEinsumPathProvider(EinsumPathProvider provider);
}
