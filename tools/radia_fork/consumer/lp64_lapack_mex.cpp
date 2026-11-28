#include "mex.h"
#define main lp64_oracle_main
#include "lapack_check.cpp"
#undef main

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *[])
{
  if (nlhs != 1 || nrhs != 0)
    mexErrMsgIdAndTxt("ngs:lp64:args", "One output and no input required");
  nonfinite = false;
  plhs[0] = mxCreateLogicalScalar(lp64_oracle_main() == 0);
}
