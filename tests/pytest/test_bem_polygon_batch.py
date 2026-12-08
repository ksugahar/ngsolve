import numpy as np
import pytest

from ngsolve.bem import LaplacePolygonBatch


@pytest.mark.parametrize("operation", ["sl", "grad_sl", "dl"])
def test_laplace_polygon_batch(operation):
    vertices = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]])
    offsets = np.array([0, 4], dtype=np.uint32)
    points = np.array([[.1, .2, .3], [.1, .2, -.3], [.5, .5, 0.],
                       [.5, 0., 0.], [0., 0., 0.], [100., 200., 300.]])
    polygons = np.zeros(len(points), dtype=np.uint32)
    normals = np.array([[0., 0., 1.]]) if operation == "dl" else np.empty((0, 3))
    args = vertices, offsets, polygons, points, normals, operation
    reference, _ = LaplacePolygonBatch(*args, "reference")
    result, timing = LaplacePolygonBatch(*args, "cpu-kernel")
    np.testing.assert_array_equal(np.isfinite(result), np.isfinite(reference))
    assert result.shape == reference.shape
    assert timing["download_bytes"] == result.nbytes
    # The coplanar double-layer principal value is identically zero.
    if operation == "dl":
        np.testing.assert_array_equal(result[2:5], reference[2:5])
    with pytest.raises(ValueError, match="polygon index"):
        LaplacePolygonBatch(vertices, offsets, polygons + 1, points, normals, operation, "reference")
