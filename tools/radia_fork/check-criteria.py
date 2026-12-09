"""Apply the fork numeric criteria to a completed device probe and trace."""
import json
from pathlib import Path
import sys

solver = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
witness = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
residency = json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))
cases = solver["cases"]
assert set(cases) == {"H1", "HCurl", "HDiv", "H1-BDDC", "H1-1M"}
assert all(case["passed"] for case in cases.values())
assert set(witness["cases"]) == {"H1", "HCurl", "HDiv"}
assert all(case["passed"] for case in witness["cases"].values())
assert all(case["action_error"] <= 1e-12 for case in cases.values())
bddc = cases["H1-BDDC"]
iteration_delta = bddc["gpu_iterations"] - bddc["cpu_iterations"]
assert abs(iteration_delta) <= 1, iteration_delta
for name in ("H1", "HCurl", "HDiv", "H1-1M"):
    case = cases[name]
    for metric in ("relative_solution_error", "true_residual"):
        assert case[metric] <= 1e-10, (name, metric, case[metric])
assert residency["passed"] and residency["application_matrix_transfers"] == 0
print(json.dumps({"bddc_iteration_delta": iteration_delta, "residency": residency}, indent=2))
