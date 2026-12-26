"""Compare serial and distributed solves on the same mesh."""
import argparse
import json
from pathlib import Path

from mpi4py import MPI
from netgen.csg import unit_cube
from netgen.meshing import Mesh as NetgenMesh
from ngsolve import (
    BilinearForm, CoefficientFunction, GridFunction, HCurl, H1, InnerProduct,
    Integrate, LinearForm, Mesh, Preconditioner, curl, dx, grad,
)
from ngsolve.krylovspace import CGSolver
from pyngcore import MPI_Comm


def solve(mesh, space, exact, differential, mass):
    u, v = space.TnT()
    a = BilinearForm(space)
    a += InnerProduct(differential(u), differential(v)) * dx
    f = LinearForm(space)
    if mass:
        a += InnerProduct(u, v) * dx
        f += InnerProduct(exact, v) * dx
    else:
        f += 2 * v * dx
    pre = Preconditioner(a, "local")
    a.Assemble()
    f.Assemble()
    solution = GridFunction(space)
    solver = CGSolver(a.mat, pre.mat, tol=1e-12, maxiter=500)
    solution.vec.data = solver * f.vec
    error = solution - exact
    return Integrate(InnerProduct(solution, solution), mesh), Integrate(InnerProduct(error, error), mesh)


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", type=Path)
    mode.add_argument("--compare", type=Path)
    args = parser.parse_args()

    world = MPI.COMM_WORLD
    comm = MPI_Comm(world)
    if world.rank == 0:
        mesh = unit_cube.GenerateMesh(maxh=0.2)
        expected_elements = len(list(mesh.Elements3D()))
        if world.size > 1:
            mesh.Distribute(comm)
    else:
        mesh = NetgenMesh.Receive(comm)

    expected_elements = world.bcast(expected_elements if world.rank == 0 else None)
    local_elements = world.allgather(len(list(mesh.Elements3D())))
    assert sum(local_elements) == expected_elements, local_elements
    assert all(local_elements[1:]), local_elements
    mesh = Mesh(mesh)
    results = {
        "poisson": solve(mesh, H1(mesh, order=2, dirichlet=".*"), CoefficientFunction(0), grad, False),
        "hcurl": solve(mesh, HCurl(mesh, order=0), CoefficientFunction((1, 0, 0)), curl, True),
    }
    assert results["poisson"][0] > 0
    assert results["hcurl"][1] < 1e-18, results
    if args.write:
        assert world.size == 1
        args.write.write_text(json.dumps(results) + "\n", encoding="utf-8")
    else:
        assert world.size > 1
        serial = json.loads(args.compare.read_text(encoding="utf-8"))
        for name, values in results.items():
            for value, reference in zip(values, serial[name]):
                assert abs(value - reference) <= 1e-10, (name, value, reference)
    if world.rank == 0:
        print(json.dumps({"local_elements": local_elements, "results": results}))


if __name__ == "__main__":
    main()
