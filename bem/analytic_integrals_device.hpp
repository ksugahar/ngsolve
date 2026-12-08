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
  // Density holds four scalars per polygon: the value at its first vertex and the XYZ gradient.
  // Only the component of the gradient tangent to the face contributes.
  // The caller supplies a queue for the device and orders all work on these buffers.
  template <typename T>
  void LaunchLaplaceAffinePolygonBatch (const std::shared_ptr<ngs_gpu::Device> & device,
                                       ngs_gpu::Queue & queue,
                                       const ngs_gpu::TypedBuffer<T> & vertices,
                                       const ngs_gpu::TypedBuffer<unsigned> & offsets,
                                       const ngs_gpu::TypedBuffer<unsigned> & polygons,
                                       const ngs_gpu::TypedBuffer<T> & points,
                                       const ngs_gpu::TypedBuffer<T> & density,
                                       const ngs_gpu::TypedBuffer<T> & result,
                                       unsigned count, bool gradient);

  extern template NGS_DLL_HEADER void LaunchLaplaceAffinePolygonBatch<float>
    (const std::shared_ptr<ngs_gpu::Device> &, ngs_gpu::Queue &, const ngs_gpu::TypedBuffer<float> &,
     const ngs_gpu::TypedBuffer<unsigned> &, const ngs_gpu::TypedBuffer<unsigned> &,
     const ngs_gpu::TypedBuffer<float> &, const ngs_gpu::TypedBuffer<float> &,
     const ngs_gpu::TypedBuffer<float> &, unsigned, bool);
  extern template NGS_DLL_HEADER void LaunchLaplaceAffinePolygonBatch<double>
    (const std::shared_ptr<ngs_gpu::Device> &, ngs_gpu::Queue &, const ngs_gpu::TypedBuffer<double> &,
     const ngs_gpu::TypedBuffer<unsigned> &, const ngs_gpu::TypedBuffer<unsigned> &,
     const ngs_gpu::TypedBuffer<double> &, const ngs_gpu::TypedBuffer<double> &,
     const ngs_gpu::TypedBuffer<double> &, unsigned, bool);
}

#endif
