import numpy as np
import pytest
from ngsolve.fmm import SingularMLExpansion


@pytest.mark.parametrize("dipoles", [False, True])
@pytest.mark.parametrize("strength", [2., 1+2j, np.array(3.)])
def test_scalar_strength(dipoles, strength):
    points = np.array([[.1, 0, 0], [0, .2, 0], [0, 0, .3]])

    def evaluate(q):
        expansion = SingularMLExpansion((0, 0, 0), 1., 1e-3)
        if dipoles:
            expansion.AddDipoles(points, np.eye(3), q)
        else:
            expansion.AddCharges(points, q)
        return expansion.Evaluate(np.array([[3., 1., 2.]]))

    np.testing.assert_allclose(evaluate(strength), evaluate(np.full(3, strength)), rtol=1e-12)
