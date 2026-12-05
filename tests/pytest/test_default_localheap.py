"""Exercise Python assembly with the default heap in a fresh one-thread process."""

import os
from pathlib import Path
import subprocess
import sys


def test_default_localheap_single_thread():
    suite = Path(__file__).parent
    env = {**os.environ, "NGS_NUM_THREADS": "1"}
    env.pop("PYTEST_PLUGINS", None)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "--runslow",
            "-p",
            "no:cacheprovider",
            "test_fespace_diffops.py::test_fespaces_3d",
            "test_mcs_stress_space.py::test_dual_set_reproduces[fi2-prism]",
            "test_mcs_stress_space.py::test_dual_set_reproduces[fi2-warped prism]",
        ],
        cwd=suite,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
