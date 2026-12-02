"""Record native wheel imports and reject PARDISO imports."""
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import pefile

report = {}
for wheel in sorted(Path(sys.argv[1]).glob("*.whl")):
    with ZipFile(wheel) as archive:
        for name in archive.namelist():
            if Path(name).suffix.lower() not in {".dll", ".pyd"}:
                continue
            pe = pefile.PE(data=archive.read(name), fast_load=True)
            pe.parse_data_directories(directories=[
                pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_IMPORT"],
                pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT"],
            ])
            imports = {}
            for field in ("DIRECTORY_ENTRY_IMPORT", "DIRECTORY_ENTRY_DELAY_IMPORT"):
                for entry in getattr(pe, field, ()):
                    dll = entry.dll.decode("ascii")
                    symbols = [symbol.name.decode("ascii") for symbol in entry.imports if symbol.name]
                    if "pardiso" in dll.lower() or any("pardiso" in symbol.lower() for symbol in symbols):
                        raise RuntimeError(f"PARDISO import in {wheel.name}/{name}")
                    imports.setdefault(dll, []).extend(symbols)
            report[f"{wheel.name}/{name}"] = imports
if not any(dll.lower().startswith("mkl_rt") for imports in report.values() for dll in imports):
    raise RuntimeError("The NGSolve wheel has no oneMKL runtime import")
Path(sys.argv[2]).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
