#include <analytic_integrals_device.hpp>
#include <gpukernel.hpp>
#include <map>
#include <mutex>

namespace ngsbem
{
  extern const std::string code_analytic_integrals_gpu;
  using namespace ngs_gpu;

  template <typename T>
  void LaunchLaplacePolygonBatch (const std::shared_ptr<Device> & device,
                                 const TypedBuffer<T> & vertices,
                                 const TypedBuffer<unsigned> & offsets,
                                 const TypedBuffer<unsigned> & polygons,
                                 const TypedBuffer<T> & points,
                                 const TypedBuffer<T> & normals,
                                 const TypedBuffer<T> & result,
                                 unsigned count, LaplacePolygonOperation operation)
  {
    if (!count) return;
    if (!device || !vertices || !offsets || !polygons || !points || !normals || !result)
      throw ngcore::Exception("Laplace polygon batch requires a device and six buffers");
    bool gradient = operation == LaplacePolygonOperation::SingleLayerGradient;
    bool double_layer = operation == LaplacePolygonOperation::DoubleLayer;
    if (count > UINT_MAX/3 || vertices.Size() > UINT_MAX ||
        offsets.Size() < 2 || offsets.Size() > UINT_MAX/3 ||
        polygons.Size() < count || points.Size()/3 < count ||
        result.Size()/(gradient ? 3 : 1) < count ||
        (double_layer && normals.Size()/3 < offsets.Size()-1))
      throw ngcore::Exception("Laplace polygon batch buffer size mismatch");
    if constexpr (std::is_same_v<T,double>)
      if (!device->HasFloat64())
        throw ngcore::Exception("Laplace polygon batch requires a float64 device or float buffers");

    static std::mutex mutex;
    static std::map<std::shared_ptr<Device>,std::shared_ptr<Kernel>> kernels;
    std::lock_guard guard(mutex);
    auto & kernel = kernels[device];
    if (!kernel)
      {
        std::string type = std::is_same_v<T,double> ? "double" : "float";
        std::string source = code_analytic_integrals_gpu;
        for (size_t pos = 0; (pos = source.find("REAL",pos)) != std::string::npos; pos += type.size())
          source.replace(pos,4,type);
        kernel = device->CompileSource(code_gpukernel+source)->GetKernel("laplace_polygon");
      }

    unsigned group = device == GetCpuDevice() ? 1 : std::min<size_t>(128,device->MaxThreadsPerGroup());
    device->DefaultQueue()->Launch(kernel, {(count+group-1)/group}, {group},
                                  {vertices,offsets,polygons,points,normals,result,count,int(operation)});
  }

  template NGS_DLL_HEADER void LaunchLaplacePolygonBatch<float>
    (const std::shared_ptr<Device> &, const TypedBuffer<float> &,
     const TypedBuffer<unsigned> &, const TypedBuffer<unsigned> &,
     const TypedBuffer<float> &, const TypedBuffer<float> &,
     const TypedBuffer<float> &, unsigned, LaplacePolygonOperation);
  template NGS_DLL_HEADER void LaunchLaplacePolygonBatch<double>
    (const std::shared_ptr<Device> &, const TypedBuffer<double> &,
     const TypedBuffer<unsigned> &, const TypedBuffer<unsigned> &,
     const TypedBuffer<double> &, const TypedBuffer<double> &,
     const TypedBuffer<double> &, unsigned, LaplacePolygonOperation);
}
