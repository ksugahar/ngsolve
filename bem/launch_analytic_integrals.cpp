#include <analytic_integrals_device.hpp>
#include <gpukernel.hpp>
#include <map>
#include <mutex>

namespace ngsbem
{
  extern const std::string code_analytic_integrals_gpu;
  using namespace ngs_gpu;

  namespace
  {
    std::mutex polygon_kernel_mutex;

    template <typename T>
    std::shared_ptr<Kernel> GetPolygonKernel (const std::shared_ptr<Device> & device, bool affine)
    {
      static std::map<std::shared_ptr<Device>,std::pair<std::shared_ptr<Kernel>,std::shared_ptr<Kernel>>> cache;
      auto & kernels = cache[device];
      if (!kernels.first)
        {
          std::string type = std::is_same_v<T,double> ? "double" : "float";
          std::string source = code_analytic_integrals_gpu;
          for (size_t pos = 0; (pos = source.find("REAL",pos)) != std::string::npos; pos += type.size())
            source.replace(pos,4,type);
          auto library = device->CompileSource(code_gpukernel+source);
          auto constant = library->GetKernel("laplace_polygon");
          auto weighted = library->GetKernel("laplace_polygon_affine");
          kernels = { std::move(constant), std::move(weighted) };
        }
      return affine ? kernels.second : kernels.first;
    }
  }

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

    std::lock_guard guard(polygon_kernel_mutex);
    auto kernel = GetPolygonKernel<T>(device,false);

    unsigned group = device == GetCpuDevice() ? 1 : std::min<size_t>(128,device->MaxThreadsPerGroup());
    device->DefaultQueue()->Launch(kernel, {(count+group-1)/group}, {group},
                                  {vertices,offsets,polygons,points,normals,result,count,int(operation)});
  }

  template <typename T>
  void LaunchLaplaceAffinePolygonBatch (const std::shared_ptr<Device> & device, Queue & queue,
                                       const TypedBuffer<T> & vertices, const TypedBuffer<unsigned> & offsets,
                                       const TypedBuffer<unsigned> & polygons, const TypedBuffer<T> & points,
                                       const TypedBuffer<T> & density, const TypedBuffer<T> & result,
                                       unsigned count, bool gradient)
  {
    if (!count) return;
    if (!device || !vertices || !offsets || !polygons || !points || !density || !result)
      throw ngcore::Exception("Affine Laplace polygon batch requires a device and six buffers");
    if (count > UINT_MAX/3 || vertices.Size() > UINT_MAX ||
        offsets.Size() < 2 || offsets.Size()-1 > UINT_MAX/4 || density.Size()/4 < offsets.Size()-1 ||
        polygons.Size() < count || points.Size()/3 < count || result.Size()/(gradient ? 3 : 1) < count)
      throw ngcore::Exception("Affine Laplace polygon batch buffer size mismatch");
    if constexpr (std::is_same_v<T,double>)
      if (!device->HasFloat64())
        throw ngcore::Exception("Affine Laplace polygon batch requires a float64 device or float buffers");

    std::lock_guard guard(polygon_kernel_mutex);
    auto kernel = GetPolygonKernel<T>(device,true);
    unsigned group = device == GetCpuDevice() ? 1 : std::min<size_t>(128,device->MaxThreadsPerGroup());
    queue.Launch(kernel, {(count+group-1)/group}, {group},
                 {vertices,offsets,polygons,points,density,result,count,int(gradient)});
  }

  template NGS_DLL_HEADER void LaunchLaplaceAffinePolygonBatch<float>
    (const std::shared_ptr<Device> &, Queue &, const TypedBuffer<float> &,
     const TypedBuffer<unsigned> &, const TypedBuffer<unsigned> &,
     const TypedBuffer<float> &, const TypedBuffer<float> &, const TypedBuffer<float> &, unsigned, bool);
  template NGS_DLL_HEADER void LaunchLaplaceAffinePolygonBatch<double>
    (const std::shared_ptr<Device> &, Queue &, const TypedBuffer<double> &,
     const TypedBuffer<unsigned> &, const TypedBuffer<unsigned> &,
     const TypedBuffer<double> &, const TypedBuffer<double> &, const TypedBuffer<double> &, unsigned, bool);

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
