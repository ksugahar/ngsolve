import numpy as np

import ngsolve as ng
from ngsolve.meshes import MakeStructured2DMesh


def test_affine_quad_jacobian_has_both_rows():
    mesh = MakeStructured2DMesh(quads=True, nx=3, ny=4)
    jacobian = ng.specialcf.JacobianMatrix(2)
    np.testing.assert_array_equal(
        np.asarray(jacobian(mesh(1 / 12, 1 / 16))).reshape(2, 2),
        [[1 / 3, 0], [0, 1 / 4]],
    )
