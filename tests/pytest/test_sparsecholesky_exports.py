"""Verify that external MSVC consumers can resolve the real block solves."""
import pathlib
import re
import subprocess
import sys

import pytest


@pytest.mark.skipif(sys.platform != "win32", reason="requires MSVC DLL exports")
def test_sparsecholesky_real_block_exports():
    import netgen

    dll = pathlib.Path(netgen.__file__).with_name("libngsolve.dll")
    exports = subprocess.check_output(
        ["dumpbin", "/nologo", "/exports", str(dll)],
        text=True,
        errors="replace",
    )
    for method in ("SolveBlock", "SolveBlockT"):
        # MSVC encodes both the member template argument and class scalar as N (double).
        symbol = f"??${method}@N@?$SparseCholesky@N@ngla@@"
        assert re.search(r"^\s+\d+\s+[0-9A-F]+\s+[0-9A-F]+\s+" + re.escape(symbol), exports, re.M), symbol
