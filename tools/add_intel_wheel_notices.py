"""Attach the Intel static-runtime notice to the exact repaired wheels."""
import argparse
import base64
import csv
import hashlib
import io
import json
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile


parser = argparse.ArgumentParser()
parser.add_argument("evidence", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
args.output.mkdir()
# GNU ld -t -t prints extracted objects as (archive)member.
extract = re.compile(r"\((/opt/intel/[^()\r\n]+/(?P<name>[^/()]+\.a))\)(?P<member>[^\s]+)")
projects = (("netgen", "netgen_mesher_radia-*.whl"), ("ngsolve", "ngsolve_radia-*.whl"))
archives = {}
for project, _ in projects:
    log = (args.evidence / f"{project}-build.log").read_text(encoding="utf-8", errors="replace")
    members = {}
    for match in extract.finditer(log):
        members.setdefault(match["name"], set()).add(match["member"])
    archives[project] = {name: sorted(values) for name, values in sorted(members.items())}
(args.evidence / "intel-static-members.json").write_text(
    json.dumps(archives, indent=2) + "\n", encoding="utf-8"
)
compiler = (args.evidence / "intel-version.txt").read_text(encoding="utf-8").splitlines()[0]
reviewed = {"libimf.a", "libirc.a"}
license_url = "https://www.intel.com/content/www/us/en/content-details/777700/intel-end-user-license-agreement-for-developer-tools-august-2024.html"
def record_fields(payload):
    digest = base64.urlsafe_b64encode(hashlib.sha256(payload).digest()).rstrip(b"=").decode()
    return "sha256=" + digest, str(len(payload))


def verify_record(archive, record):
    files = {member.filename for member in archive.infolist() if not member.is_dir()}
    rows = csv.reader(io.StringIO(archive.read(record).decode("utf-8"), newline=""))
    for name, digest, size in rows:
        if name not in files:
            raise ValueError(f"Unexpected or duplicate RECORD entry: {name}")
        files.remove(name)
        expected = ("", "") if name == record else record_fields(archive.read(name))
        if (digest, size) != expected:
            raise ValueError(f"RECORD hash or size mismatch: {name}")
    if files:
        raise ValueError(f"Files missing from RECORD: {sorted(files)}")


receipts = {}
for project, pattern in projects:
    extracted = set(archives[project])
    if not extracted or extracted - reviewed:
        raise SystemExit(f"Unreviewed Intel archives for {project}: {sorted(extracted - reviewed)}")
    wheel, = (args.evidence / "wheelhouse").glob(pattern)
    out = args.output / wheel.name
    notice = (
        "Intel oneAPI DPC++/C++ compiler runtime\n\n"
        f"Compiler: {compiler}\n"
        f"Statically linked archives: {', '.join(sorted(extracted))}\n"
        "License: Intel End User License Agreement for Developer Tools (Version August 2024)\n"
        f"{license_url}\n"
    ).encode("utf-8")
    row_stream = io.StringIO(newline="")
    record_writer = csv.writer(row_stream, lineterminator="\n")
    with ZipFile(wheel) as old, ZipFile(out, "w", compression=ZIP_DEFLATED) as new:
        record, = [name for name in old.namelist() if name.endswith(".dist-info/RECORD")]
        dist_info = record.removesuffix("/RECORD")
        notice_name = f"{dist_info}/licenses/Intel/Static-Runtime-NOTICE.txt"
        assert notice_name not in old.namelist()

        def write_recorded(member, payload):
            new.writestr(member, payload)
            name = member if isinstance(member, str) else member.filename
            record_writer.writerow((name, *record_fields(payload)))

        for member in old.infolist():
            if member.filename == record:
                continue
            if member.is_dir():
                new.writestr(member, b"")
                continue
            payload = old.read(member)
            if member.filename == f"{dist_info}/METADATA":
                headers, sep, description = payload.partition(b"\n\n")
                assert sep
                headers += b"\nLicense-File: Intel/Static-Runtime-NOTICE.txt"
                payload = headers + sep + description
            write_recorded(member, payload)
        write_recorded(notice_name, notice)
        record_writer.writerow((record, "", ""))
        new.writestr(record, row_stream.getvalue().encode())
    with ZipFile(wheel) as before, ZipFile(out) as after:
        verified = set(after.namelist()) - set(before.namelist())
        assert verified == {notice_name}
        assert after.testzip() is None
        for member in set(before.namelist()) - {record, f"{dist_info}/METADATA"}:
            assert before.read(member) == after.read(member), member
        assert after.read(notice_name) == notice
        verify_record(after, record)
    with wheel.open("rb") as f:
        original_hash = hashlib.file_digest(f, "sha256").hexdigest()
    with out.open("rb") as f:
        final_hash = hashlib.file_digest(f, "sha256").hexdigest()
    receipts[wheel.name] = dict(original_sha256=original_hash, sha256=final_hash, archives=sorted(extracted))
(args.output / "NOTICE-REPACK.json").write_text(json.dumps(receipts, indent=2) + "\n", encoding="utf-8")
(args.output / "wheels.sha256").write_text("".join(f"{x['sha256']}  {name}\n" for name, x in receipts.items()), encoding="utf-8", newline="\n")
