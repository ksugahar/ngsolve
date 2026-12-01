"""Check the r19 structure-only copy gate against an Nsight SQLite capture."""
import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("trace", type=Path)
parser.add_argument("solver", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
cases = json.loads(args.solver.read_text(encoding="utf-8"))["cases"]
assert set(cases) == {"H1", "HCurl", "HDiv", "H1-BDDC", "H1-1M"}
assert all(case["passed"] for case in cases.values())
assert cases["H1-1M"]["ndof"] == 1_000_000

analysis_kernels = {
    "adjncy_ker", "radix_sort_ker", "supernode_dependant_ker",
    "define_superpanel_ker", "offsets_par_ker", "supernode_map_ker",
}
numeric_starts = []
analysis_intervals = []
with closing(sqlite3.connect(args.trace.resolve().as_uri() + "?mode=ro", uri=True)) as db:
    kernels = db.execute("""
        SELECT k.start, s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN StringIds s ON s.id=k.shortName
        WHERE s.value IN ('xadj_ker','copy_matrix_ker') ORDER BY k.start
    """).fetchall()
    pending = None
    for start, name in kernels:
        if name == "xadj_ker" and pending is None:
            pending = start
        if name == "copy_matrix_ker":
            numeric_starts.append(start)
            if pending is not None:
                analysis_intervals.append((pending, start))
                pending = None
    assert len(analysis_intervals) == 4, analysis_intervals
    copies = db.execute("""
        SELECT start, end, bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY
        WHERE copyKind=2 AND bytes>16 ORDER BY start
    """).fetchall()
    vectors = {}
    for case in cases.values():
        for row in case["transfers"]:
            if row["direction"] == "D2H" and row["payload"] in {"probe.output","result.re"}:
                size = row["bytes"]
                vectors[size] = vectors.get(size, 0) + 1
    structure_bytes = 0
    control_bytes = 0
    for start, end, size in copies:
        kernel = db.execute("""
            SELECT s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName
            WHERE k.end < ? ORDER BY k.end DESC LIMIT 1
        """, (start,)).fetchone()
        kernel = kernel[0] if kernel else None
        analysis = any(lo <= start and end <= hi for lo, hi in analysis_intervals)
        if analysis and kernel in analysis_kernels:
            structure_bytes += size
        elif analysis and kernel == "compute_hybrid_minimum_chunk_size_ker" and size == 32:
            control_bytes += size
        elif kernel in {"multiply", "k_axpy"} and vectors.get(size, 0):
            vectors[size] -= 1
        else:
            raise RuntimeError(f"Unattributed device-to-host copy: {size} bytes after {kernel}")
    assert not any(vectors.values()), vectors
    assert structure_bytes > 0
args.output.write_text(json.dumps({
    "passed": True, "vendor_analysis_structure_d2h_bytes": structure_bytes,
    "vendor_bulk_control_d2h_bytes": control_bytes, "application_matrix_transfers": 0,
    "method": "Trace intervals, kernel attribution and application vector ledger",
}, indent=2) + "\n", encoding="utf-8")
