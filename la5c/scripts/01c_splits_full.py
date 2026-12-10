"""Full-cohort splits: the same rule as 01b_splits_sweep.py (fps_order seed 42; train order[:N], val order[N:N+2],
reference = b0 + order[26:] = 38 directions), written under $L/full/ instead of dirsweep/.
For pilot subjects it also checks that the 6-dir train set and the 38-dir reference equal dirsweep's.
Out: $L/full/n{06,12,24}/<sub>/splits/, $L/full/ref38/<sub>/splits/
Usage: $PY scripts/01c_splits_full.py sub-XXXXX ..."""
import importlib.util
import os
import json
import sys
from pathlib import Path

import numpy as np

L = Path(os.environ["L"])
LA5C = Path(os.environ["LA5C"])
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "shared/sparse_bench"))
spec = importlib.util.spec_from_file_location("ms", Path(__file__).resolve().parents[2] / "shared/sparse_bench/make_splits.py")
ms = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ms)
SEED, POOL, LEVELS = 42, 26, (6, 12, 24)

for s in sys.argv[1:]:
    d = LA5C / s / "dwi"
    b, g = np.loadtxt(d / f"{s}_dwi.bval"), np.loadtxt(d / f"{s}_dwi.bvec")
    g = g.T if g.shape[0] == 3 else g
    b0, dw = np.where(b < 50)[0], np.where(b >= 50)[0]
    assert len(dw) == 64 and len(b0) == 1, (s, len(dw), len(b0))
    order = dw[ms.fps_order(g[dw], seed=SEED)]
    te = sorted(order[POOL:])
    for n in (None, *LEVELS):
        tr, va = (sorted(order[:n]), sorted(order[n:n + 2])) if n else ([], [])
        sets = dict(b0=sorted(b0), train=tr, val=va, test=te, input=sorted([*b0, *tr, *va]), ref=sorted([*b0, *te]))
        o = L / "full" / (f"n{n:02d}" if n else "ref38") / s / "splits"
        o.mkdir(parents=True, exist_ok=True)
        for k, v in sets.items():
            (o / f"{k}_indices.txt").write_text(",".join(str(int(i)) for i in v) + "\n")
        summ = dict(subject=s, rule=f"fps_order seed {SEED}: train order[:N], val order[N:N+2], reference order[{POOL}:]",
                    counts={k: len(v) for k, v in sets.items()},
                    min_angle_train_deg=round(ms.min_angle(g[tr]), 1) if n else None)
        (o / "splits.json").write_text(json.dumps(summ, indent=1))
    old = L / "dirsweep/n06" / s / "splits"
    if old.exists():
        for k in ("train", "val", "test", "ref", "input"):
            assert (old / f"{k}_indices.txt").read_text() == (L / "full/n06" / s / f"splits/{k}_indices.txt").read_text(), (s, k)
        print(s, "pilot: identical to dirsweep/n06")
    print(s, "ok; train", sorted(order[:6].tolist()), "ref", len(te), "dirs")
