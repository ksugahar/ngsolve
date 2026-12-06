#include <ngstd.hpp>
#include <cuda_runtime_api.h>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <sstream>
#include "cudss_cholesky.hpp"
#include "cudss_device_csr.hpp"
#include <cudss.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#include <climits>
#include <cstdlib>
#endif

namespace ngla
{
  using namespace ngstd;
  // ---------------------------------------------------------------- loader

  namespace
  {
    struct CuDSSApi
    {
      decltype(&cudssCreate) Create = nullptr;
      decltype(&cudssDestroy) Destroy = nullptr;
      decltype(&cudssConfigCreate) ConfigCreate = nullptr;
      decltype(&cudssConfigSet) ConfigSet = nullptr;
      decltype(&cudssConfigDestroy) ConfigDestroy = nullptr;
      decltype(&cudssDataCreate) DataCreate = nullptr;
      decltype(&cudssDataDestroy) DataDestroy = nullptr;
      decltype(&cudssDataGet) DataGet = nullptr;
      decltype(&cudssExecute) Execute = nullptr;
      decltype(&cudssMatrixCreateCsr) MatrixCreateCsr = nullptr;
      decltype(&cudssMatrixCreateDn) MatrixCreateDn = nullptr;
      decltype(&cudssMatrixDestroy) MatrixDestroy = nullptr;
      decltype(&cudssGetProperty) GetProperty = nullptr;
      std::string path, report;
    };

    std::mutex api_mutex;
    CuDSSApi * api = nullptr;

#ifdef _WIN32
    std::string ModulePath (HMODULE h)
    {
      wchar_t buf[32768];
      DWORD n = GetModuleFileNameW (h, buf, 32768);
      if (n == 0 || n >= 32768) throw Exception ("cuDSS: GetModuleFileNameW failed");
      int len = WideCharToMultiByte (CP_UTF8, 0, buf, int(n), nullptr, 0, nullptr, nullptr);
      std::string s(len, '\0');
      WideCharToMultiByte (CP_UTF8, 0, buf, int(n), s.data(), len, nullptr, nullptr);
      return s;
    }
    std::wstring Wide (const std::string & s)
    {
      int len = MultiByteToWideChar (CP_UTF8, 0, s.data(), int(s.size()), nullptr, 0);
      std::wstring w(len, L'\0');
      MultiByteToWideChar (CP_UTF8, 0, s.data(), int(s.size()), w.data(), len);
      return w;
    }
    bool SameFile (const std::string & a, const std::string & b)
    {
      // compare the files themselves (case, 8.3 names, \\?\ prefixes)
      auto open = [] (const std::string & p) {
        return CreateFileW (Wide(p).c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                            nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr); };
      HANDLE ha = open(a), hb = open(b);
      bool same = false;
      BY_HANDLE_FILE_INFORMATION ia, ib;
      if (ha != INVALID_HANDLE_VALUE && hb != INVALID_HANDLE_VALUE &&
          GetFileInformationByHandle (ha, &ia) && GetFileInformationByHandle (hb, &ib))
        same = ia.dwVolumeSerialNumber == ib.dwVolumeSerialNumber &&
          ia.nFileIndexHigh == ib.nFileIndexHigh && ia.nFileIndexLow == ib.nFileIndexLow;
      if (ha != INVALID_HANDLE_VALUE) CloseHandle (ha);
      if (hb != INVALID_HANDLE_VALUE) CloseHandle (hb);
      return same;
    }
#endif

    const CuDSSApi & Api ()
    {
      std::lock_guard<std::mutex> lock(api_mutex);
      if (!api)
        throw Exception ("cuDSS is not loaded: call LoadCuDSS with the absolute path of the pinned library first");
      return *api;
    }

    void Check (cudssStatus_t st, const char * what)
    {
      if (st != CUDSS_STATUS_SUCCESS)
        throw Exception (std::string("cuDSS: ") + what + " failed, status " + ToString(int(st)));
    }
    void CheckCuda (cudaError_t err, const char * what)
    {
      if (err != cudaSuccess)
        throw Exception (std::string("cuDSS route: ") + what + ": " + cudaGetErrorString(err));
    }
  }

  std::string LoadCuDSS (const std::string & path, int major, int minor, int patch)
  {
    std::lock_guard<std::mutex> lock(api_mutex);
    if (api)
      {
        if (api->path != path)
          throw Exception ("cuDSS is already loaded from " + api->path + ", not " + path);
        return api->report;
      }
    auto a = std::make_unique<CuDSSApi>();
    a->path = path;
    std::ostringstream rep;
#ifdef _WIN32
    if (HMODULE pre = GetModuleHandleW (L"cudss64_0.dll"))
      if (!SameFile (ModulePath(pre), path))
        throw Exception ("cuDSS: another cudss64_0.dll is already loaded: " + ModulePath(pre));
    HMODULE h = LoadLibraryExW (Wide(path).c_str(), nullptr,
                                LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    if (!h) throw Exception ("cuDSS: cannot load " + path + " (error " + ToString(int(GetLastError())) + ")");
    std::string loaded = ModulePath(h);
    if (!SameFile (loaded, path))
      throw Exception ("cuDSS: loaded " + loaded + " instead of " + path);
    rep << "{\"cudss\": \"" << loaded << "\"";
    if (HMODULE cb = GetModuleHandleW (L"cublas64_12.dll"))
      rep << ", \"cublas\": \"" << ModulePath(cb) << "\"";
    if (HMODULE cl = GetModuleHandleW (L"cublasLt64_12.dll"))
      rep << ", \"cublasLt\": \"" << ModulePath(cl) << "\"";
    auto sym = [h] (const char * name) {
      auto p = GetProcAddress (h, name);
      if (!p) throw Exception (std::string("cuDSS: missing entry point ") + name);
      return (void*)p; };
#else
    void * h = dlopen (path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) throw Exception ("cuDSS: cannot load " + path + ": " + dlerror());
    auto sym = [h] (const char * name) {
      void * p = dlsym (h, name);
      if (!p) throw Exception (std::string("cuDSS: missing entry point ") + name);
      return p; };
    Dl_info info;
    if (!dladdr (sym("cudssCreate"), &info) || !info.dli_fname)
      throw Exception ("cuDSS: cannot identify the loaded library");
    char r1[PATH_MAX], r2[PATH_MAX];
    if (!realpath (info.dli_fname, r1) || !realpath (path.c_str(), r2) || std::string(r1) != r2)
      throw Exception (std::string("cuDSS: loaded ") + info.dli_fname + " instead of " + path);
    rep << "{\"cudss\": \"" << r1 << "\"";
#endif
#define CUDSS_SYM(field, name) a->field = reinterpret_cast<decltype(a->field)>(sym(#name))
    CUDSS_SYM(Create, cudssCreate); CUDSS_SYM(Destroy, cudssDestroy);
    CUDSS_SYM(ConfigCreate, cudssConfigCreate); CUDSS_SYM(ConfigDestroy, cudssConfigDestroy);
    CUDSS_SYM(ConfigSet, cudssConfigSet);
    CUDSS_SYM(DataCreate, cudssDataCreate); CUDSS_SYM(DataDestroy, cudssDataDestroy);
    CUDSS_SYM(DataGet, cudssDataGet); CUDSS_SYM(Execute, cudssExecute);
    CUDSS_SYM(MatrixCreateCsr, cudssMatrixCreateCsr); CUDSS_SYM(MatrixCreateDn, cudssMatrixCreateDn);
    CUDSS_SYM(MatrixDestroy, cudssMatrixDestroy);
    CUDSS_SYM(GetProperty, cudssGetProperty);
#undef CUDSS_SYM
    int v[3];
    Check (a->GetProperty (MAJOR_VERSION, &v[0]), "GetProperty");
    Check (a->GetProperty (MINOR_VERSION, &v[1]), "GetProperty");
    Check (a->GetProperty (PATCH_LEVEL, &v[2]), "GetProperty");
    if (v[0] != major || v[1] != minor || v[2] != patch)
      throw Exception ("cuDSS: " + path + " is version " + ToString(v[0]) + "." + ToString(v[1]) + "." +
                       ToString(v[2]) + ", the pin is " + ToString(major) + "." + ToString(minor) + "." + ToString(patch));
    rep << ", \"version\": \"" << v[0] << "." << v[1] << "." << v[2] << "\"}";
    a->report = rep.str();
    api = a.release();     // the library stays loaded for the process
    return api->report;
  }

  void SolveAssembledDeviceCsr (std::int64_t n, std::int64_t nnz, const std::int64_t * rows, const std::int64_t * cols,
                                const double * values, const double * rhs, double * solution,
                                std::vector<std::pair<std::string, double>> & timings)
  {
    const auto & api = Api();
    struct SolveState
    {
      const CuDSSApi & api;
      cudssHandle_t handle = nullptr;
      cudssConfig_t config = nullptr;
      cudssData_t data = nullptr;
      cudssMatrix_t matrix = nullptr, right = nullptr, result = nullptr;

      ~SolveState()
      {
        if (result) api.MatrixDestroy(result);
        if (right) api.MatrixDestroy(right);
        if (matrix) api.MatrixDestroy(matrix);
        if (data) api.DataDestroy(handle, data);
        if (config) api.ConfigDestroy(config);
        if (handle) api.Destroy(handle);
      }
    };
    SolveState state{api};
    Check (api.Create(&state.handle), "create assembled solver");
    Check (api.ConfigCreate(&state.config), "create assembled configuration");
    // cuDSS computes the permutation from the graph on the host. Matrix values stay on the device.
    const cudssReorderingAlg_t ordering = CUDSS_REORDERING_ALG_NESTED_DISSECTION;
    Check (api.ConfigSet(state.config, CUDSS_CONFIG_REORDERING_ALG, &ordering, sizeof(ordering)),
           "select nested dissection for the device-assembled CSR");
    Check (api.DataCreate(state.handle, &state.data), "create assembled factor data");
    Check (api.MatrixCreateCsr(&state.matrix, n, n, nnz, const_cast<std::int64_t*>(rows), nullptr,
                               const_cast<std::int64_t*>(cols), const_cast<double*>(values),
                               CUDSS_R_64I, CUDSS_R_64I, CUDSS_R_64F, CUDSS_MTYPE_SPD,
                               CUDSS_MVIEW_LOWER, CUDSS_BASE_ZERO), "create assembled CSR descriptor");
    Check (api.MatrixCreateDn(&state.right, n, 1, n, const_cast<double*>(rhs),
                              CUDSS_R_64F, CUDSS_LAYOUT_COL_MAJOR), "create assembled RHS descriptor");
    Check (api.MatrixCreateDn(&state.result, n, 1, n, solution,
                              CUDSS_R_64F, CUDSS_LAYOUT_COL_MAJOR), "create assembled solution descriptor");
    const auto execute = [&](cudssPhase_t phase, const char * label, const char * metric)
    {
      auto start = std::chrono::steady_clock::now();
      Check (api.Execute(state.handle, phase, state.config, state.data,
                         state.matrix, state.result, state.right), label);
      CheckCuda (cudaStreamSynchronize(nullptr), label);
      timings.emplace_back(metric, std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count());
    };
    execute(CUDSS_PHASE_ANALYSIS, "analyze assembled CSR", "cudss_analysis_seconds");
    int64_t factor_nnz = 0, estimates[16] = {};
    size_t metric_bytes = 0;
    if (api.DataGet(state.handle, state.data, CUDSS_DATA_LU_NNZ, &factor_nnz, sizeof(factor_nnz), &metric_bytes)
        == CUDSS_STATUS_SUCCESS && metric_bytes == sizeof(factor_nnz))
      timings.emplace_back("cudss_factor_entries", factor_nnz);
    if (api.DataGet(state.handle, state.data, CUDSS_DATA_MEMORY_ESTIMATES, estimates, sizeof(estimates), &metric_bytes)
        == CUDSS_STATUS_SUCCESS && metric_bytes == sizeof(estimates))
      timings.emplace_back("cudss_estimated_peak_device_bytes", estimates[1]);
    execute(CUDSS_PHASE_FACTORIZATION, "factor assembled CSR", "cudss_factor_seconds");
    int info = 0;
    size_t written = 0;
    Check (api.DataGet(state.handle, state.data, CUDSS_DATA_INFO, &info, sizeof(info), &written),
           "get assembled factor status");
    CheckCuda (cudaStreamSynchronize(nullptr), "get assembled factor status");
    if (info != 0)
      throw Exception ("CuDSSCholesky: assembled factorization failed at minor " + ToString(info));
    execute(CUDSS_PHASE_SOLVE, "solve assembled CSR", "cudss_triangular_solve_seconds");
  }

}
