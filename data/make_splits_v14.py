"""Split index files for prequal_v14 (indices into the raw 95-volume dir95_LR run).

std   = v7: diffusion volumes permuted with RandomState(42); 72 train / 6 val / 11 test.
spN   = per-shell farthest-point order (sparse_bench/make_splits.fps_order, seed 42): first N train, next 2 val, rest test.
clin20, ukb, abcd = protocol-matched splits on the same per-shell FPS order (see SPLITS.md).
Existing v7/sp6/sp10 files in data/hcp_sub<ID>_nd/preprocessed are checked for identity.
Usage: make_splits_v14.py <id> [<id> ...]
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(os.environ["ANGULAR_SR"])
sys.path.insert(0, str(Path(os.environ["LOBEINR_REPO"]) / "shared/sparse_bench"))
from make_splits import fps_order  # noqa: E402

N_VAL = 2
# per shell: (n_train, n_val, n_test or None = rest); a missing shell is excluded from the split entirely
PROTOCOLS = {
    "sp6": {1000: (6, 2, None), 2000: (6, 2, None), 3000: (6, 2, None)},
    "sp10": {1000: (10, 2, None), 2000: (10, 2, None), 3000: (10, 2, None)},
    "clin20": {1000: (20, 2, None)},
    "ukb": {1000: (23, 2, None), 2000: (23, 2, None)},
    "abcd": {1000: (15, 2, None), 2000: (15, 2, None), 3000: (24, 2, None)},
}


def shell(b: float) -> int:
    return int(np.round(b / 1000.0) * 1000)


def read_idx(p: Path) -> list[int]:
    return sorted(int(x) for x in p.read_text().strip().split(","))


def main() -> None:
    for sid in sys.argv[1:]:
        S = f"hcp_sub{sid}"
        raw = ROOT / "data" / S / "raw"
        b = np.loadtxt(raw / "dwi.bval")
        g = np.loadtxt(raw / "dwi.bvec")
        g = g.T if g.shape[0] == 3 else g
        b0 = np.where(b < 50)[0]
        diff = np.where(b >= 50)[0]
        shells = sorted({shell(x) for x in b[diff]})
        orders = {}
        for s in shells:
            vols = np.array([i for i in diff if shell(b[i]) == s])
            orders[s] = vols[fps_order(g[vols])]
        splits = {}
        p = np.random.RandomState(42).permutation(diff)
        splits["std"] = {"train": p[:72], "val": p[72:78], "test": p[78:]}
        for tag, plan in PROTOCOLS.items():
            tr, va, te = [], [], []
            for s, (nt, nv, nte) in plan.items():
                o = orders[s]
                tr += o[:nt].tolist()
                va += o[nt:nt + nv].tolist()
                te += (o[nt + nv:] if nte is None else o[nt + nv:nt + nv + nte]).tolist()
            splits[tag] = {"train": np.array(tr), "val": np.array(va), "test": np.array(te, dtype=int)}
        out = ROOT / "data_v14" / S / "splits"
        summary = {"subject": S, "b0": b0.tolist(), "fps_order": {str(s): o.tolist() for s, o in orders.items()},
                   "splits": {}}
        nd = ROOT / "data" / f"{S}_nd" / "preprocessed"
        for tag, sp in splits.items():
            d = out / tag
            d.mkdir(parents=True, exist_ok=True)
            used = set()
            for k in ("train", "val", "test"):
                idx = np.sort(sp[k]).astype(int)
                assert not used & set(idx.tolist())
                used |= set(idx.tolist())
                (d / f"{k}_indices.txt").write_text(",".join(map(str, idx)) + "\n")
            inp = np.sort(np.concatenate([b0, sp["train"], sp["val"]])).astype(int)
            (d / "input_indices.txt").write_text(",".join(map(str, inp)) + "\n")
            excl = sorted(set(diff.tolist()) - used)
            (d / "excluded_indices.txt").write_text(",".join(map(str, excl)) + "\n")
            per_shell = {str(s): {k: int(sum(shell(b[i]) == s for i in sp[k])) for k in ("train", "val", "test")}
                         for s in shells}
            check = {}
            old = {"std": "v7", "sp6": "sp6", "sp10": "sp10"}.get(tag)
            if old:
                for k in ("train", "val", "test"):
                    check[k] = read_idx(nd / f"{k}_indices_{old}.txt") == sorted(sp[k].tolist())
                assert all(check.values()), (S, tag, check)
            summary["splits"][tag] = {"n_input": len(inp), "n_excluded": len(excl), "per_shell": per_shell,
                                      "identical_to_existing": check or None}
            print(S, tag, "input", len(inp), "per_shell", per_shell, "excluded", len(excl),
                  "check", check or "-")
        (out / "splits.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
