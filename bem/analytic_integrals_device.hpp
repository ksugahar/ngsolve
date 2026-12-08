#ifndef FILE_ANALYTIC_INTEGRALS_DEVICE
#define FILE_ANALYTIC_INTEGRALS_DEVICE

#include <gpuwrapper.hpp>
#include <ngstd.hpp>

namespace ngsbem
{
  enum class LaplacePolygonOperation { SingleLayer, SingleLayerGradient, DoubleLayer };

  // All buffers must belong to device. XYZ triples are interleaved.
  // Offsets must delimit valid polygons, and every pair must name a polygon.
  // Normals are read only for DoubleLayer. The caller owns queue synchronization.
  template <typename T>
  void LaunchLaplacePolygonBatch (const std::shared_ptr<ngs_gpu::Device> & device,
                                 const ngs_gpu::TypedBuffer<T> & vertices,
                                 const ngs_gpu::TypedBuffer<unsigned> & offsets,
                                 const ngs_gpu::TypedBuffer<unsigned> & polygons,
                                 const ngs_gpu::TypedBuffer<T> & points,
                                 const ngs_gpu::TypedBuffer<T> & normals,
                                 const ngs_gpu::TypedBuffer<T> & result,
                                 unsigned count, LaplacePolygonOperation operation);

  extern template NGS_DLL_HEADER void LaunchLaplacePolygonBatch<float>
    (const std::shared_ptr<ngs_gpu::Device> &, const ngs_gpu::TypedBuffer<float> &,
     const ngs_gpu::TypedBuffer<unsigned> &, const ngs_gpu::TypedBuffer<unsigned> &,
     const ngs_gpu::TypedBuffer<float> &, const ngs_gpu::TypedBuffer<float> &,
     const ngs_gpu::TypedBuffer<float> &, unsigned, LaplacePolygonOperation);
  extern template NGS_DLL_HEADER void LaunchLaplacePolygonBatch<double>
    (const std::shared_ptr<ngs_gpu::Device> &, const ngs_gpu::TypedBuffer<double> &,
     const ngs_gpu::TypedBuffer<unsigned> &, const ngs_gpu::TypedBuffer<unsigned> &,
     const ngs_gpu::TypedBuffer<double> &, const ngs_gpu::TypedBuffer<double> &,
     const ngs_gpu::TypedBuffer<double> &, unsigned, LaplacePolygonOperation);
}

#endif
