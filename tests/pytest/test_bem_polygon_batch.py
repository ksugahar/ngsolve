import shutil
import sys

import numpy as np
import pytest

from ngsolve.bem import LaplacePolygonBatch


@pytest.fixture(params=["sl", "grad_sl", "dl"])
def polygon_batch(request):
    operation = request.param
    vertices = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]])
    offsets = np.array([0, 4], dtype=np.uint32)
    points = np.array([[.1, .2, .3], [.1, .2, -.3], [.5, .5, 0.],
                       [.5, 0., 0.], [0., 0., 0.], [100., 200., 300.]])
    polygons = np.zeros(len(points), dtype=np.uint32)
    normals = np.array([[0., 0., 1.]]) if operation == "dl" else np.empty((0, 3))
    return vertices, offsets, polygons, points, normals, operation


def test_laplace_polygon_reference(polygon_batch):
    vertices, offsets, polygons, points, normals, operation = polygon_batch
    reference, timing = LaplacePolygonBatch(*polygon_batch, "reference")
    assert reference.shape == (len(points), 3 if operation == "grad_sl" else 1)
    assert not timing
    if operation == "dl":
        np.testing.assert_array_equal(reference[2:5], 0)
    with pytest.raises(ValueError, match="polygon index"):
        LaplacePolygonBatch(vertices, offsets, polygons + 1, points, normals, operation, "reference")


@pytest.mark.parametrize("device", ["cpu-kernel", "gpu"])
def test_laplace_polygon_batch(polygon_batch, device):
    if device == "cpu-kernel" and (sys.platform == "win32" or shutil.which("c++") is None):
        pytest.skip("common kernel CPU JIT requires a GNU-style compiler")
    fp32 = False
    if device == "gpu":
        gpu = pytest.importorskip("ngsolve.gpu")
        if gpu.backend == "host":
            pytest.skip("no GPU device")
        fp32 = not gpu.GetGPUDevice().has_float64
    reference, _ = LaplacePolygonBatch(*polygon_batch, "reference", fp32=fp32)
    result, timing = LaplacePolygonBatch(*polygon_batch, device, fp32=fp32)
    np.testing.assert_array_equal(np.isfinite(result), np.isfinite(reference))
    assert result.shape == reference.shape
    assert timing["download_bytes"] == result.nbytes
    if polygon_batch[-1] == "dl":
        np.testing.assert_array_equal(result[2:5], reference[2:5])


def test_polygon_binding_conversions_and_result_ownership():
    vertices = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]
    points = np.asfortranarray([[.2, .2, 1.], [.3, .3, 2.]])
    normals = np.empty((0, 3))
    result, _ = LaplacePolygonBatch(vertices, [0, 3], [0, 0], points,
                                    normals, "sl", "reference")
    expected = result.copy()
    points[:] = 0
    vertices.clear()
    del points, vertices, normals
    np.testing.assert_array_equal(result, expected)
    assert result.dtype == np.float64 and result.flags.writeable
    with pytest.raises(TypeError):
        LaplacePolygonBatch(None, [0, 3], [0], [[.2, .2, 1.]],
                            np.empty((0, 3)), "sl", "reference")
