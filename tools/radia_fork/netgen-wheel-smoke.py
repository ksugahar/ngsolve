import json
import pickle
from pathlib import Path
import sys

import netgen
from pyngcore import Flags
from netgen.occ import Box, OCCGeometry, Pnt

mesh = OCCGeometry(Box(Pnt(0, 0, 0), Pnt(1, 1, 1))).GenerateMesh(maxh=0.5)
assert mesh.ne > 0
def fingerprint(value):
    return (value.ne, value.dim, tuple(tuple(pt.p) for pt in value.Points()),
            tuple(tuple(v.nr for v in el.vertices) for el in value.Elements3D()))
raw = pickle.dumps(mesh, protocol=pickle.HIGHEST_PROTOCOL)
restored = pickle.loads(raw)
assert type(restored) is type(mesh) and fingerprint(restored) == fingerprint(mesh)
flags = Flags(number=3.5, title="archive")
assert pickle.loads(pickle.dumps(flags)).ToDict() == flags.ToDict()
typed = Flags(nested={"mesh": mesh})
typed_restored = pickle.loads(pickle.dumps(typed)).ToDict()["nested"]["mesh"]
assert type(typed_restored) is type(mesh)
assert fingerprint(typed_restored) == fingerprint(mesh)
Path(sys.argv[1]).write_text(json.dumps(dict(
    occ_elements=mesh.ne, mesh_pickle_bytes=len(raw), geometry_equal=True,
    flags_pickle_equal=True, typed_flags_pickle_equal=True, version=netgen.__version__),
    indent=2) + "\n", encoding="utf-8")
