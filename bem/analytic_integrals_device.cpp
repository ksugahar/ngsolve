#ifdef NGS_PYTHON
#include <analytic_integrals.hpp>
#include <gpuwrapper.hpp>
#include <gpukernel.hpp>
#include <python_ngstd.hpp>
#include <nanobind/ndarray.h>
#include <chrono>
#include <mutex>
#include <map>
#include <climits>
#include <core/taskmanager.hpp>

namespace ngsbem
{
  extern const std::string code_analytic_integrals_gpu;
  using namespace ngs_gpu;

  namespace
  {
    std::mutex polygon_device_mutex;

    template <typename T>
    using Input = py::ndarray<py::numpy, const T, py::c_contig, py::device::cpu>;

    template <typename T>
    auto Upload (Device & device, const Input<T> & array)
    {
      auto buffer = device.NewBuffer<T>(std::max<size_t>(1, array.size()));
      if (array.size()) buffer.H2D(array.data(),array.size());
      return buffer;
    }

    template <typename T>
    py::tuple Evaluate (const Input<T> & vertices, const Input<unsigned> & offsets,
                        const Input<unsigned> & polygons, const Input<T> & points,
                        const Input<T> & normals, int operation, const string & backend)
    {
      auto triples = [](auto & a) { return a.ndim() == 2 && a.shape(1) == 3; };
      if (!triples(vertices) || !triples(points) || !triples(normals) ||
          offsets.ndim() != 1 || polygons.ndim() != 1 ||
          offsets.size() == 0 || points.shape(0) != polygons.size())
        throw py::value_error("invalid polygon batch shapes");
      size_t nv = vertices.shape(0), np = offsets.size()-1, count = polygons.size();
      if (nv > UINT_MAX/3 || count > UINT_MAX/3 || np > UINT_MAX/3 ||
          offsets.data()[0] != 0 || offsets.data()[np] != nv ||
          (operation == 2 ? size_t(normals.shape(0)) != np : normals.size() != 0))
        throw py::value_error("invalid polygon batch sizes");
      for (size_t i = 0; i < np; i++)
        if (offsets.data()[i+1] > nv || offsets.data()[i+1] < size_t(offsets.data()[i])+3)
          throw py::value_error("polygon offsets must describe at least three vertices per polygon");
      for (size_t i = 0; i < count; i++)
        if (polygons.data()[i] >= np)
          throw py::value_error("polygon index out of range");

      int width = operation == 1 ? 3 : 1;
      auto numpy = py::module_::import_("numpy");
      auto result = numpy.attr("empty")(py::make_tuple(count, width),
                                       std::is_same_v<T, float> ? "float32" : "float64");
      auto output_array = py::cast<py::ndarray<py::numpy, T, py::c_contig>>(result, false);
      auto * output = output_array.data();
      if (backend == "reference")
        {
          {
            py::gil_scoped_release release;
            auto read = [](const T * p) { return Vec<3>(p[0],p[1],p[2]); };
            ParallelFor(Range(count), [&](size_t i)
            {
              auto polygon = polygons.data()[i];
              auto start = offsets.data()[polygon];
              auto size = offsets.data()[polygon+1]-start;
              Array<Vec<3>> vert(size);
              for (size_t j = 0; j < size; j++) vert[j] = read(vertices.data() + 3*(start+j));
              auto x = read(points.data() + 3*(i));
              if (operation == 1)
                {
                  auto grad = LaplaceGradSL_Polygon(vert,x);
                  for (int j = 0; j < 3; j++) output[3*i+j] = grad(j);
                }
              else if (operation == 2)
                output[i] = LaplaceDL_Polygon(vert,x,read(normals.data() + 3*(polygon)));
              else
                output[i] = LaplaceSL_Polygon(vert,x);
            });
          }
          return py::make_tuple(result, py::dict());
        }
      auto device = backend == "cpu-kernel" ? GetCpuDevice() : GetDevice();
      if (backend == "gpu" && (!device || device == GetCpuDevice()))
        throw Exception("LaplacePolygonBatch: no GPU backend registered");
      if constexpr (std::is_same_v<T,double>)
        if (!device->HasFloat64())
          throw Exception("LaplacePolygonBatch: device requires fp32=True");

      using Clock = std::chrono::steady_clock;
      auto seconds = [](auto start) { return std::chrono::duration<double>(Clock::now()-start).count(); };
      double upload = 0, launch = 0, download = 0;
      size_t upload_bytes = 0, download_bytes = 0;
      if (count)
        {
          py::gil_scoped_release release;
          // The default queue and its staging buffers are shared with other calls here.
          std::lock_guard guard(polygon_device_mutex);
          static std::map<shared_ptr<Device>,shared_ptr<Kernel>> kernels;
          auto & kernel = kernels[device];
          if (!kernel)
            {
              string type = std::is_same_v<T,double> ? "double" : "float";
              string source = code_analytic_integrals_gpu;
              for (size_t pos = 0; (pos = source.find("REAL",pos)) != string::npos; pos += type.size())
                source.replace(pos,4,type);
              kernel = device->CompileSource(code_gpukernel+source)->GetKernel("laplace_polygon");
            }
          auto queue = device->DefaultQueue();
          auto start = Clock::now();
          auto v = Upload(*device,vertices);
          auto o = Upload(*device,offsets);
          auto p = Upload(*device,polygons);
          auto x = Upload(*device,points);
          auto n = Upload(*device,normals);
          upload = seconds(start);
          upload_bytes = vertices.nbytes()+offsets.nbytes()+polygons.nbytes()+points.nbytes()+normals.nbytes();
          auto y = device->NewBuffer<T>(count*width);
          unsigned group = backend == "cpu-kernel" ? 1 : std::min<size_t>(128,device->MaxThreadsPerGroup());
          start = Clock::now();
          queue->Launch(kernel, {unsigned((count+group-1)/group)}, {group},
                        {v,o,p,x,n,y,unsigned(count),operation});
          queue->Finish();
          launch = seconds(start);
          start = Clock::now();
          y.D2H(output,count*width);
          download = seconds(start);
          download_bytes = output_array.nbytes();
        }
      py::dict timing;
      timing["upload_bytes"] = upload_bytes;
      timing["upload_seconds"] = upload;
      timing["kernel_seconds"] = launch;
      timing["download_bytes"] = download_bytes;
      timing["download_seconds"] = download;
      return py::make_tuple(result,timing);
    }
  }

  void ExportLaplacePolygonBatch (py::module_ & m)
  {
    m.def("LaplacePolygonBatch",
          [](py::object vertices, py::object offsets, py::object polygons,
             py::object points, py::object normals, string operation, string device, bool fp32)
          {
            int op = operation == "sl" ? 0 : operation == "grad_sl" ? 1 : operation == "dl" ? 2 : -1;
            if (op < 0) throw py::value_error("operation must be sl, grad_sl or dl");
            if (device != "gpu" && device != "cpu-kernel" && device != "reference")
              throw py::value_error("device must be gpu, cpu-kernel or reference");
            auto numpy = py::module_::import_("numpy");
            auto asarray = numpy.attr("asarray");
            auto indices = [&](py::handle value) {
              return py::cast<Input<unsigned>>(asarray(value, "uint32", "C"), false);
            };
            auto evaluate = [&]<typename T>() {
              auto dtype = std::is_same_v<T, float> ? "float32" : "float64";
              auto coordinates = [&](py::handle value) {
                return py::cast<Input<T>>(asarray(value, dtype, "C"), false);
              };
              return Evaluate<T>(coordinates(vertices), indices(offsets), indices(polygons),
                                 coordinates(points), coordinates(normals), op, device);
            };
            return fp32 ? evaluate.operator()<float>() : evaluate.operator()<double>();
          }, py::arg("vertices"), py::arg("offsets"), py::arg("polygons"), py::arg("points"),
          py::arg("normals"), py::arg("operation"), py::arg("device"), py::arg("fp32")=false,
          R"doc(Evaluate one flat polygon integral per target point.
vertices and points are (N,3) tables. Offsets delimit polygons in vertices.
polygons contains one zero-based polygon index per point. Use one source
normal per polygon for dl, or an empty (0,3) table for sl and grad_sl.
Inputs must form planar polygons with noncollinear first three vertices
and nonzero edge lengths. Returns the result table and transfer timings.)doc");
  }
}

#endif // NGS_PYTHON
