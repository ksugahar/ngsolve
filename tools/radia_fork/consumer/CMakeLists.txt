cmake_minimum_required(VERSION 3.20)
project(ngs_sdk_consumer CXX)
option(CHECK_CUDA "Also link the CUDA SDK consumers (built, not run)" OFF)
option(CHECK_MEX "Link the CPU LAPACK MEX consumer" ON)
find_package(NGSolve CONFIG REQUIRED)       # with USE_CUDA it also finds CUDAToolkit

add_executable(lapack_check lapack_check.cpp)          # CPU, LP64 LAPACK
target_link_libraries(lapack_check PRIVATE ngsolve mkl_rt)

if(CHECK_MEX OR CHECK_CUDA)
  find_package(Matlab REQUIRED COMPONENTS MX_LIBRARY)
  matlab_add_mex(NAME lp64_lapack_mex SRC lp64_lapack_mex.cpp LINK_TO ngsolve mkl_rt)
endif()
if(CHECK_CUDA)
  add_executable(cuda_init_check cuda_init_check.cpp)
  target_link_libraries(cuda_init_check PRIVATE ngscudalib)
  matlab_add_mex(NAME ngs_cuda_mex SRC ngs_cuda_mex.cpp LINK_TO ngscudalib)
  matlab_add_mex(NAME ngs_cuda_saxpy_mex SRC ngs_cuda_saxpy_mex.cpp LINK_TO ngscudalib)
endif()
