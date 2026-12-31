"""Guard shared state where even identical concurrent stores are undefined.

A successful numerical run cannot detect a race between two stores of true.
"""
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_special_element_progress():
    source = (ROOT / "comp/bilinearform.cpp").read_text(encoding="utf8")
    assert "assembledspecialelements = true" not in source


def test_block_progress_clock():
    source = (ROOT / "linalg/blockjacobi.cpp").read_text(encoding="utf8")
    assert "atomic<clock_t> prevtime" in source


def test_simd_fallback():
    source = (ROOT / "comp/postproc.cpp").read_text(encoding="utf8")
    assert source.count("atomic<bool> use_simd") == 2
    assert source.count("guard(dual_integrators)") == 3


def test_display_append_order():
    source = (ROOT / "solve/python_solve.cpp").read_text(encoding="utf8")
    body = source.split('m.def("_GetValues"', 1)[1].split('m.def("_SetLocale"', 1)[0]
    assert "IterateElements" not in body or "vals_real.SetSize(next)" not in body
