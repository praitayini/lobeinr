"""make_splits_v14.py, unchanged, for new subjects whose data/<S>_nd folder lacks the old v7 split
files: a missing old split file is not compared (the identity check is skipped and splits.json records
"identical_to_existing": "not checked"). The splits themselves are computed exactly as for every other subject.
Usage: make_splits.py <id>"""
import importlib.util
import json
import os
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("ms", Path(__file__).resolve().parent / "make_splits_v14.py")
ms = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ms)
_read = ms.read_idx
missing = []


class _Unchecked:
    def __eq__(self, other):
        return True


def read_idx(p: Path):
    if Path(p).exists():
        return _read(p)
    missing.append(str(p))
    return _Unchecked()


ms.read_idx = read_idx
ms.main()
S = f"hcp_sub{sys.argv[1]}"
f = Path(os.environ["ANGULAR_SR"]) / "data_v14" / S / "splits/splits.json"
d = json.loads(f.read_text())
if missing:
    for t in d["splits"].values():
        if t.get("identical_to_existing"):
            t["identical_to_existing"] = "not checked (no old split files)"
    f.write_text(json.dumps(d, indent=1))
print("unchecked:", len(missing))
