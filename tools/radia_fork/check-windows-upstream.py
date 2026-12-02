"""Measure and compare the same Windows suite with matching upstream builds."""
import ctypes as c
from ctypes import wintypes as w
import json
from pathlib import Path
import subprocess
import sys

class Basic(c.Structure):
    _fields_ = [("process_time",c.c_int64),("job_time",c.c_int64),("flags",w.DWORD),
                ("ws_min",c.c_size_t),("ws_max",c.c_size_t),("active_limit",w.DWORD),
                ("affinity",c.c_size_t),("priority",w.DWORD),("scheduling",w.DWORD)]

class Limits(c.Structure):
    _fields_ = [("basic",Basic),("io",c.c_uint64*6),("process_memory",c.c_size_t),
                ("job_memory",c.c_size_t),("peak_process",c.c_size_t),("peak_job",c.c_size_t)]

kernel=c.WinDLL("kernel32",use_last_error=True)
kernel.CreateJobObjectW.argtypes=[c.c_void_p,w.LPCWSTR]
kernel.CreateJobObjectW.restype=w.HANDLE
kernel.GetCurrentProcess.restype=w.HANDLE
kernel.SetInformationJobObject.argtypes=[w.HANDLE,c.c_int,c.c_void_p,w.DWORD]
kernel.AssignProcessToJobObject.argtypes=[w.HANDLE,w.HANDLE]
kernel.QueryInformationJobObject.argtypes=[w.HANDLE,c.c_int,c.c_void_p,w.DWORD,c.c_void_p]
job=kernel.CreateJobObjectW(None,None)
if not job:
    raise c.WinError(c.get_last_error())
limits=Limits()
limits.basic.flags=0x100|0x200|0x2000
limits.process_memory = limits.job_memory = 8 << 30
if not kernel.SetInformationJobObject(job,9,c.byref(limits),c.sizeof(limits)):
    raise c.WinError(c.get_last_error())
if not kernel.AssignProcessToJobObject(job,kernel.GetCurrentProcess()):
    raise c.WinError(c.get_last_error())
assert kernel.QueryInformationJobObject(job,9,c.byref(limits),c.sizeof(limits),None)
assert limits.job_memory==8<<30

from collections import defaultdict
import ngsolve as ng
import pytest
from ngsolve.solvers import mkl_pardiso

ng.SetNumThreads(1)
if (not ng.config.USE_UMFPACK or ng.config.USE_NGSOLVE_OPENBLAS
        or not ng.config.USE_MKL or mkl_pardiso._pardiso is not None):
    raise RuntimeError("Expected UMFPACK, oneMKL BLAS, and no PARDISO backend")
stock = sys.argv[2] == "--stock"
baseline = json.loads(Path(__file__).with_name("windows-upstream-baseline.json").read_text(encoding="utf-8"))
source = Path(__file__).resolve().parents[2]
tree = subprocess.check_output(["git", "rev-parse", "HEAD:tests/pytest"], cwd=source, text=True).strip()
if tree != baseline["test_tree"]:
    raise RuntimeError("The pytest tree differs from the measured stock baseline")
out = Path(sys.argv[1])


class Comparison:
    def __init__(self):
        self.reports = defaultdict(dict)
        self.collection_errors = []
        self.excluded = None
        self.collected = 0

    @pytest.hookimpl(tryfirst=True)
    def pytest_collection_modifyitems(self, config, items):
        self.collected = len(items)
        expected = baseline["deselected"]
        excluded = [item for item in items if item.nodeid == expected]
        if len(excluded) != 1:
            raise pytest.UsageError(f"Expected exactly one {expected}")
        self.excluded = expected
        items.remove(excluded[0])
        config.hook.pytest_deselected(items=excluded)

    def pytest_collectreport(self, report):
        if report.failed:
            self.collection_errors.append(report.nodeid)

    def pytest_runtest_logreport(self, report):
        self.reports[report.nodeid][report.when] = report.outcome


def local_id(node):
    return node.removeprefix("tests/pytest/")


def main():
    comparison = Comparison()
    code = pytest.main([
        "-v", "-p", "no:cacheprovider", "--ignore=mpi_only",
        "-o", "faulthandler_timeout=300", f"--junitxml={out / 'ngsolve.xml'}",
    ], plugins=[comparison])
    assert kernel.QueryInformationJobObject(job, 9, c.byref(limits), c.sizeof(limits), None)

    passed = set()
    failed = set()
    harness_errors = set()
    for id_with_prefix, phases in comparison.reports.items():
        node = local_id(id_with_prefix)
        if any(phases.get(phase) == "failed" for phase in ("setup", "teardown")):
            harness_errors.add(node)
        if phases.get("call") == "failed":
            failed.add(node)
        elif phases.get("call") == "passed":
            passed.add(node)

    if stock:
        stock_failures = failed
    else:
        measured = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
        if not measured["passed"] or measured["test_tree"] != tree:
            raise RuntimeError("Expected a successful stock comparison on the same test tree")
        stock_failures = set(measured["also_fails_upstream"])
    required = stock_failures | set(baseline["must_pass"])
    missing = required - {local_id(node) for node in comparison.reports}
    regressions = failed - stock_failures
    missing_passes = set() if stock else set(baseline["must_pass"]) - passed
    success = (
        code in (0, 1) and comparison.collected == baseline["collected"]
        and len(comparison.reports) == comparison.collected - 1
        and limits.job_memory == baseline["memory_limit_bytes"]
        and not (missing or regressions or missing_passes or harness_errors or comparison.collection_errors)
    )
    receipt = {
        "passed": success, "test_tree": tree, "stock": stock, "runtime": ng.__version__, "collected": comparison.collected,
        "deselected": comparison.excluded, "memory_limit_bytes": limits.job_memory,
        "peak_bytes": limits.peak_job, "pytest_exit": int(code),
        "also_fails_upstream": sorted(failed & stock_failures),
        "fork_only": sorted(regressions), "required_passes_missing": sorted(missing_passes),
        "missing_tests": sorted(missing), "harness_errors": sorted(harness_errors),
        "collection_errors": comparison.collection_errors,
    }
    (out / "upstream-comparison.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
