# Radia fork of NGSolve

This fork follows upstream NGSolve with targeted fixes, generic device FEM
assembly and CUDA solvers, and wheel build tooling. The Netgen gitlink names
the matching Netgen fork revision.

The wheels use upstream's Python bindings and SuiteSparse UMFPACK with upstream
inverse selection. The Windows builder uses oneMKL LP64. The Linux reference builder uses OpenBLAS on x86-64 and NVPL on aarch64. The CUDA wheel consumes the same Netgen source as the
CPU wheel. Use GCC for Linux builds.

Build the Windows pair with `tools/radia_fork/build_wheels.ps1` and the Linux
pair with `tools/radia_fork/build_wheels.sh`. For offline Linux builds, set
`UMFPACK_DIR` to the installed static SuiteSparse tree built against the
same BLAS/LAPACK provider.

## Fork divergences

1. PARDISO is unavailable in the fork. MKL can supply dense BLAS and LAPACK,
   and sparse direct solves use sparsecholesky or UMFPACK.
