"""Give the three known LocalHeap cases more memory in isolated test processes."""
import os
import subprocess
import sys

import pytest


_CASES = {
    ("test_fespace_diffops.py", "test_fespaces_3d"),
    ("test_mcs_stress_space.py", "test_dual_set_reproduces[fi2-prism]"),
    ("test_mcs_stress_space.py", "test_dual_set_reproduces[fi2-warped prism]"),
}

_CHILD = """
import sys
import ngsolve
import pytest

ngsolve.SetHeapSize(64_000_000)
raise SystemExit(pytest.main(sys.argv[1:]))
"""


@pytest.hookimpl(tryfirst=True)
def pytest_pyfunc_call(pyfuncitem):
    if (pyfuncitem.path.name, pyfuncitem.name) not in _CASES:
        return None

    env = os.environ.copy()
    env.pop("PYTEST_PLUGINS", None)
    target = f"{pyfuncitem.path}::{pyfuncitem.nodeid.split('::', 1)[1]}"
    result = subprocess.run(
        [
            sys.executable, "-c", _CHILD, "-q", "--runslow",
            "-p", "no:cacheprovider", target,
        ],
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    print(result.stdout, end="")
    if result.returncode:
        pytest.fail(f"Isolated 64 MB LocalHeap test failed: {target}", pytrace=False)
    return True
