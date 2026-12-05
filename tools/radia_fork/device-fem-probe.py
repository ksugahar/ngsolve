"""Exercise the NGSolve device FEM interface on explicit straight tetrahedra."""
import argparse
import json
import math
import traceback
from pathlib import Path
import numpy as np
import ngsolve as ng
from ngsolve.meshes import MakeStructured3DMesh


def integration_data(fes, elements, kind, native, mass):
    mesh = fes.mesh
    rule = ng.IntegrationRule(ng.ET.TET, 2 * int(fes.globalorder) + 2)
    points = [tuple(p) for p in rule.points]
    laws = {
        "H1": (native.LAW_GRAD, native.LAW_VALUE),
        "HCurl": (native.LAW_CURL, native.LAW_COVARIANT),
        "HDiv": (native.LAW_DIVERGENCE, native.LAW_CONTRAVARIANT),
    }
    tables = []
    jacobians = []
    for element in elements:
        eid = ng.ElementId(ng.VOL, int(element.nr))
        fe, trafo = fes.GetFE(eid), mesh.GetTrafo(eid)
        samples = []
        jacobian = []
        for point in points:
            mapped = trafo(*point)
            matrix = np.asarray(mapped.jacobi).reshape(3, 3)
            jacobian.append(matrix)
            if mass:
                values = np.asarray(fe.CalcShape(*point))
            elif kind == "H1":
                values = np.asarray(fe.CalcDShape(*point))
            elif kind == "HDiv":
                values = np.asarray(fe.CalcDivShape(*point))
            else:
                physical = np.asarray(fe.CalcCurlShape(mapped))
                values = (np.linalg.det(matrix) * np.linalg.solve(matrix, physical.T)).T
            samples.append(values.reshape(len(fes.GetDofNrs(eid)), -1))
        table = np.zeros((len(points), samples[0].shape[0], 3))
        table[..., :samples[0].shape[1]] = samples
        tables.append(table)
        jacobians.append(jacobian)
    return dict(law=laws[kind][mass], nq=len(points), affine=False,
                table=np.ascontiguousarray(tables), weights=np.array(rule.weights, dtype=np.float64),
                jacobian=np.ascontiguousarray(jacobians), dgeo=None, tensor=None)


def skewed_mesh(x, y, z):
    return (
        x+.137*y+.323*z+.031*math.sin(1.2*x+2.5*y+3.1*z),
        y+.311*x+.251*z+.024*math.cos(2.2*x-1.5*y+4*z),
        z+.172*x+.195*y+.027*math.sin(3.3*x+2.1*y-1.45*z),
    )


def witness_matrix(dev, ref, ndof):
    values, columns, offsets = map(np.asarray, ref.CSR())
    rows = np.repeat(np.arange(ndof), np.diff(offsets).astype(np.int64))
    expected = np.zeros((ndof, ndof))
    expected[rows, columns] = values
    # With one nonzero per reference slot, equality of action support and the
    # native CSR entry count proves there are no additional structural zeros.
    threshold = float(np.max(np.abs(values))) * 1e-12
    assert np.min(np.abs(values)) > threshold, "test case must expose every structural entry"
    actual = np.empty_like(expected)
    probe = np.zeros(ndof)
    for column in range(ndof):
        probe[column] = 1.0
        actual[:, column] = dev.probe_action(0, probe)
        probe[column] = 0.0
    error = np.linalg.norm(actual-expected) / np.linalg.norm(expected)
    pattern_equal = np.array_equal(abs(actual) > threshold, expected != 0)
    assert pattern_equal and error <= 1e-12, (pattern_equal,error)
    return dict(pattern_equal=pattern_equal, relative_values_error=float(error))


def checked_transfers(dev):
    allowed_uploads = ("mesh.", "table.", "coef.", "rhs.", "lift.")
    ledger = dev.ledger()
    for item in ledger:
        name, direction = item["payload"], item["direction"]
        if direction == "H2D":
            assert name.startswith(allowed_uploads) or name == "probe.input", item
        elif direction == "D2H":
            assert name in {"probe.output", "result.re", "scalar.control", "scalar.krylov"}, item
        else:
            raise AssertionError(item)
    return ledger


def probe(kind, native, axis, bddc=False, witness=False):
    mesh = MakeStructured3DMesh(hexes=False, nx=axis, ny=axis, nz=axis, mapping=skewed_mesh)
    fes = ng.H1(mesh, order=2, wb_withedges=False) if bddc else getattr(ng, kind)(mesh, order=1)
    elements = list(mesh.Elements(ng.VOL))
    assert all(e.type == ng.ET.TET for e in elements)
    dofs = np.array([fes.GetDofNrs(e) for e in elements], dtype=np.int32)
    free = np.array(list(fes.FreeDofs()), dtype=np.int32)
    trial, test = fes.TnT()
    derivative = {"H1": ng.grad, "HCurl": ng.curl, "HDiv": ng.div}[kind]
    ref = ng.BilinearForm(fes, symmetric=False)
    cell_weight = ng.GridFunction(ng.L2(mesh, order=0))
    cell_values = cell_weight.vec.FV().NumPy()
    cell_values[:] = np.random.default_rng(709).uniform(0.8, 1.2, cell_values.size)
    ref += (cell_weight * ng.InnerProduct(derivative(trial), derivative(test))
            + ng.InnerProduct(trial, test)) * ng.dx
    preconditioner = ng.Preconditioner(ref, "bddc", coarsetype="h1amg") if bddc else None
    with ng.TaskManager():
        ref.Assemble()
    coeff = np.broadcast_to([1., 0., 1., 1., 0., 1.], (len(elements), 6)).copy()
    coeff[:, 0] = [cell_values[cell_weight.space.GetDofNrs(e)[0]] for e in elements]
    group = dict(dim=3, ne=len(elements), nl=dofs.shape[1], ncls=len(elements), ngeo=0,
                 dofs=dofs, cls=np.arange(len(elements), dtype=np.int32), nodes=None, coef=coeff,
                 stiff=integration_data(fes, elements, kind, native, False),
                 mass=integration_data(fes, elements, kind, native, True))
    dev = native.System(fes.ndof, False, [group], free)
    rowptr = np.asarray(ref.mat.CSR()[2])
    assert dev.nonzeros() == rowptr[-1], (kind, dev.nonzeros(), rowptr[-1])
    if witness:
        return dict(space=kind, ndof=fes.ndof, nnz=dev.nonzeros(), **witness_matrix(dev, ref.mat, fes.ndof))
    x = ref.mat.CreateRowVector()
    x.FV().NumPy()[:] = np.random.default_rng(701).standard_normal(fes.ndof)
    y = ref.mat.CreateColVector()
    y.data = ref.mat * x
    expected = y.FV().NumPy().copy()
    actual = np.asarray(dev.probe_action(0, x.FV().NumPy()))
    action_error = np.linalg.norm(actual - expected) / np.linalg.norm(expected)
    assert action_error <= 1e-12, (kind, action_error)
    if bddc:
        return compare_bddc(fes, dofs, ref, preconditioner, dev, y, expected, action_error)
    inv = ref.mat.Inverse(freedofs=fes.FreeDofs(), inverse="sparsecholesky")
    x.data = inv * y
    desired = x.FV().NumPy().copy()
    dev.setup_cudss()
    solved = dev.solve(expected, None, None, None, 1e-10, 200, 1e-10)
    error = np.linalg.norm(solved["x_re"] - desired) / np.linalg.norm(desired)
    assert error <= 1e-8 and solved["true_residual"] <= 1e-10, (kind, error, solved["true_residual"])
    ledger = checked_transfers(dev)
    return dict(space=kind, ndof=fes.ndof, nnz=dev.nonzeros(), action_error=float(action_error),
                relative_solution_error=float(error), true_residual=float(solved["true_residual"]),
                transfers=ledger)


def compare_bddc(fes, dofs, ref, pre, dev, rhs, expected, action_error):
    tolerance = 1e-8
    wire = np.array([fes.CouplingType(d) == ng.COUPLING_TYPE.WIREBASKET_DOF for d in range(fes.ndof)])
    local = wire[dofs]
    assert np.all(local == local[0])
    wb = np.flatnonzero(local[0]).astype(np.int32)
    interior = np.flatnonzero(~local[0]).astype(np.int32)
    wb_of_dof = np.full(fes.ndof, -1, dtype=np.int32)
    wb_of_dof[wire] = np.arange(np.count_nonzero(wire), dtype=np.int32)
    split = [dict(nw=len(wb), ni=len(interior), wb_local=wb, int_local=interior)]
    hierarchy = dev.setup_bddc(split, wb_of_dof, int(wire.sum()), 0, 0, None, None, 1, 50, 0.25)
    x, r, z, p, q = [rhs.CreateVector() for _ in range(5)]
    x[:] = 0
    r.data = rhs
    r_arr = r.FV().NumPy()
    p_arr = p.FV().NumPy()
    q_arr = q.FV().NumPy()
    z_arr = z.FV().NumPy()
    with ng.TaskManager():
        z.data = pre.mat * r
        p.data = z
        rho = float(r_arr @ z_arr)
        for iteration in range(1, 501):
            q.data = ref.mat * p
            curvature = float(p_arr @ q_arr)
            assert rho > 0 and curvature > 0, (rho, curvature)
            alpha = rho / curvature
            x.data += alpha * p
            r.data -= alpha * q
            if np.linalg.norm(r_arr) <= tolerance * np.linalg.norm(expected):
                break
            z.data = pre.mat * r
            next_rho = float(r_arr @ z_arr)
            p.data *= next_rho / rho
            p.data += z
            rho = next_rho
        else:
            raise RuntimeError("CPU BDDC/CG did not converge in 500 iterations")
    got = dev.solve(expected, None, None, None, tolerance, 500, 1e-6)
    desired = x.FV().NumPy()
    error = np.linalg.norm(got["x_re"] - desired) / np.linalg.norm(desired)
    result = dict(space="H1", order=2, ndof=fes.ndof, nnz=dev.nonzeros(), action_error=float(action_error),
                  cpu_iterations=iteration, gpu_iterations=got["iterations"], hierarchy=hierarchy,
                  relative_solution_error=float(error), true_residual=got["true_residual"], transfers=checked_transfers(dev))
    result["passed"] = abs(got["iterations"] - iteration) <= 1 and error <= 10*tolerance and got["true_residual"] <= 1e-6
    return result


def large_tetra_capacity(native):
    # Replicas of a translated reference tetrahedron. Use a closed-form P1
    # stiffness and mass matrix as an independent oracle for the batched solve.
    count = 250_000
    ndof = 4 * count
    order = np.arange(ndof, dtype=np.int32).reshape(count, 4)
    rule = ng.IntegrationRule(ng.ET.TET, 4)
    points = np.array([tuple(p) for p in rule.points])
    weights = np.asarray(rule.weights, dtype=np.float64)
    nq = len(points)
    gradients = np.vstack((np.eye(3), -np.ones(3)))
    shapes = np.column_stack((points, 1-points.sum(axis=1)))
    jacobian = np.ascontiguousarray(np.broadcast_to(np.eye(3), (count, nq, 3, 3)))
    gradient_table = np.ascontiguousarray(np.broadcast_to(gradients, (1, nq, 4, 3)))
    mass_table = np.zeros((1, nq, 4, 3))
    mass_table[0, :, :, 0] = shapes
    common = dict(nq=nq, affine=False, weights=weights, jacobian=jacobian, dgeo=None, tensor=None)
    group = dict(dim=3, ne=count, nl=4, ncls=1, ngeo=0, dofs=order,
                 cls=np.zeros(count, dtype=np.int32), nodes=None,
                 coef=np.tile([1., 0., 1., 1., 0., 1.], (count, 1)),
                 stiff=dict(common, law=native.LAW_GRAD, table=gradient_table),
                 mass=dict(common, law=native.LAW_VALUE, table=mass_table))
    dev = native.System(ndof, False, [group], np.ones(ndof, dtype=np.int32))
    cpu = gradients @ gradients.T / 6 + (np.ones((4, 4)) + np.eye(4)) / 120
    x = np.random.default_rng(931).normal(size=(count, 4))
    rhs = np.ascontiguousarray(x @ cpu.T).reshape(-1)
    action = dev.probe_action(0, x.reshape(-1))
    action_error = np.linalg.norm(action - rhs) / np.linalg.norm(rhs)
    dev.setup_cudss()
    result = dev.solve(rhs, None, None, None, 1e-10, 200, 1e-10)
    error = np.linalg.norm(result["x_re"] - x.reshape(-1)) / np.linalg.norm(x)
    nnz = dev.nonzeros()
    return dict(space="H1", model="independent affine tetrahedra", ndof=ndof, nnz=nnz,
                expected_nnz=count*16, action_error=float(action_error), relative_solution_error=float(error),
                true_residual=result["true_residual"], peak_device_bytes=dev.peak_device_bytes(),
                transfers=checked_transfers(dev),
                passed=bool(nnz == count*16 and action_error <= 1e-12 and error <= 1e-8 and result["true_residual"] <= 1e-10))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--axis", type=int, default=2)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--witness", action="store_true")
    args = parser.parse_args()
    ng.SetNumThreads(1)
    from ngsolve import ngscuda
    assert not hasattr(ngscuda, "CuDSSCholesky"), "legacy cuDSS API is selectable"
    runtime = ngscuda.LoadCuDSS()
    native = ngscuda._device_fem
    tests = {kind: (lambda kind=kind: probe(kind, native, args.axis, witness=args.witness)) for kind in ("H1", "HCurl", "HDiv")}
    if args.full:
        tests["H1-BDDC"] = lambda: probe("H1", native, args.axis, bddc=True)
        tests["H1-1M"] = lambda: large_tetra_capacity(native)
    cases = {}
    for name, run in tests.items():
        try:
            result = run()
            result.setdefault("passed", True)
            cases[name] = result
        except Exception:
            cases[name] = dict(passed=False, traceback=traceback.format_exc())
        args.report.write_text(json.dumps(dict(cases=cases), indent=2) + "\n", encoding="utf-8")
    if not all(case["passed"] for case in cases.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
