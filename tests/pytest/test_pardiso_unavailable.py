"""Verify that loading MKL does not register a PARDISO backend."""
import subprocess
import sys

import ngsolve as ng
import pytest


def test_pardiso_unavailable():
    # Other tests import the availability module during suite collection.
    subprocess.run(
        [sys.executable, "-I", "-B", "-c",
         "import sys; import ngsolve; "
         "assert 'ngsolve.solvers.mkl_pardiso' not in sys.modules"],
        check=True,
    )
    assert not hasattr(ng.la, "_GetMKLFunctions")
    assert {"pardiso", "pardisospd"}.isdisjoint(ng.la.GetAvailableSolvers())
    default = ng.la.BaseMatrix.GetDefaultInverseType()
    assert default not in {"pardiso", "pardisospd"}

    from ngsolve.meshes import MakeStructured2DMesh

    space = ng.H1(MakeStructured2DMesh(nx=1, ny=1), order=1)
    u, v = space.TnT()
    matrix = ng.BilinearForm(u * v * ng.dx).Assemble().mat
    for name in ("pardiso", "pardisospd"):
        with pytest.raises(Exception, match="PARDISO.*sparsecholesky.*umfpack"):
            matrix.Inverse(inverse=name)
        with pytest.raises(Exception, match="PARDISO.*sparsecholesky.*umfpack"):
            ng.la.BaseMatrix.SetDefaultInverseType(name)
    assert ng.la.BaseMatrix.GetDefaultInverseType() == default
