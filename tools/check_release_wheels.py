"""Validate CPU wheel identity and compare its version with PyPI (read only)."""
import email
import json
from pathlib import Path
import sys
import tomllib
from urllib.request import urlopen
from zipfile import ZipFile

from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version

project = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8"))["project"]
name, expected = project["name"], Version(project["version"])
if len(sys.argv) < 2:
    raise SystemExit("Supply at least one built wheel")

for argument in sys.argv[1:]:
    wheel = Path(argument)
    wheel_name, version, _, _ = parse_wheel_filename(wheel.name)
    with ZipFile(wheel) as archive:
        metadata_path, = [path for path in archive.namelist() if path.endswith(".dist-info/METADATA")]
        metadata = email.message_from_bytes(archive.read(metadata_path))
    if (wheel_name != canonicalize_name(name) or canonicalize_name(metadata["Name"]) != wheel_name
            or Version(metadata["Version"]) != version or version != expected
            or version.is_prerelease or version.local is not None):
        raise SystemExit(f"{wheel.name}: expected final {name} {expected}")

with urlopen(f"https://pypi.org/pypi/{name}/json", timeout=30) as response:
    published = json.load(response)
latest = max(Version(value) for value in published["releases"])
if expected <= latest:
    raise SystemExit(f"{name} {expected} must be newer than the latest PyPI version {latest}")
print(f"{name} {expected} > PyPI {latest} ({len(sys.argv) - 1} wheels)")
