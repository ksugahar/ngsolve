import pytest
from netgen.libngpy._meshing import NgException

from ngsolve import BilinearForm, H1, dx
from ngsolve.config import USE_UMFPACK
from ngsolve.meshes import MakeStructured2DMesh


def test_explicit_umfpack_inverse_matches_build_configuration():
    mesh = MakeStructured2DMesh(nx=2, ny=2)
    fes = H1(mesh, order=1)
    u, v = fes.TnT()
    a = BilinearForm(u * v * dx).Assemble()
    if USE_UMFPACK:
        assert a.mat.Inverse(fes.FreeDofs(), inverse="umfpack") is not None
    else:
        with pytest.raises(NgException, match="no inverse available for type umfpack"):
            a.mat.Inverse(fes.FreeDofs(), inverse="umfpack")
