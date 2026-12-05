#include <core/python_ngcore.hpp>

#include "../ngstd/python_ngstd.hpp"
#include "cuda_linalg.hpp"
#include "cuda_device.hpp"
#ifdef NGS_USE_CUDSS
#include "cudss_cholesky.hpp"
#endif

// TODO: always use ngs_cuda?
using namespace ngbla;
using namespace ngla;
using namespace ngs_cuda;

NB_MODULE(_ngscuda, m) {
  NanobindModuleInit();

  InitCUDA(1);
  InitCudaDevice();      // register as ngs_gpu backend
  InitCuLinalg();

  m.def("InitCuLinalg", &InitCuLinalg, "Initializing cuda linalg.");
  
  m.def("CreateDevMatrix", [] (BaseMatrix &mat)
          {
            return CreateDevMatrix(mat);
          });
    



#ifdef NGS_USE_CUDSS
  m.def("_LoadCuDSS", &LoadCuDSS, py::arg("path"), py::arg("major"), py::arg("minor"), py::arg("patch"));
#endif



  // ExportDemo(m);
}

