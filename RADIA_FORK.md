# Radia fork of NGSolve

This fork follows upstream NGSolve with targeted fixes, generic device FEM
assembly and CUDA solvers, and wheel build tooling. The Netgen gitlink names
the matching Netgen fork revision.

The wheels use upstream's Python bindings and SuiteSparse UMFPACK with upstream
inverse selection. The builders supply CPU BLAS and LAPACK without compiling
the MKL PARDISO backend. The CUDA wheel consumes the same Netgen source as the
CPU wheel. Use GCC for Linux builds.

Build the Windows pair with `tools/radia_fork/build_wheels.ps1` and the Linux
pair with `tools/radia_fork/build_wheels.sh`. The latter can use an installed
SuiteSparse tree via `UMFPACK_DIR` for offline builds.
