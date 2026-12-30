"""Compare assembled and matrix-free action with a serial reference."""
import ngsolve as ng
import numpy as np
from netgen.geom2d import unit_square


def test_parallel_coloring_covers_every_element():
    mesh = ng.Mesh(unit_square.GenerateMesh(maxh=0.12))

    def actions():
        space = ng.H1(mesh, order=1)
        u, v = space.TnT()
        form = ng.BilinearForm(space, symmetric=True)
        form += ng.InnerProduct(ng.grad(u), ng.grad(v)) * ng.dx
        x = ng.GridFunction(space)
        x.vec.FV().NumPy()[:] = np.arange(space.ndof)
        y = x.vec.CreateVector()
        form.Apply(x.vec, y)
        form.AssembleLinearization(x.vec)
        return np.array([y.FV().NumPy().copy(),
                         (form.mat * x.vec).Evaluate().FV().NumPy().copy()])

    reference = actions()
    with ng.TaskManager():
        for _ in range(32):
            np.testing.assert_allclose(actions(), reference, rtol=0, atol=1e-8)
