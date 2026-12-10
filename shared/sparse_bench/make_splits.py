"""Deterministic sparse splits: per shell, greedy farthest-point selection on +-g.

For each shell a fresh RandomState(42) picks the starting direction (rng.randint over that shell's
directions); each next point maximizes the minimum antipodally-symmetric angle to the chosen set.
train = first N points, val = next 2, test = all remaining directions of the shell.
Files hold all-volume indices of diffusion volumes only (b0s excluded), comma-separated, ascending,
like the v7 files. Because the ordering is shared, sp6 train is a subset of sp10 train, etc.
"""
from __future__ import annotations

import json

import numpy as np

from common import B0_THR, nominal_shell
from sb_common import ROOT, data_dir

PLAN = {"ppmi_sub3105": [6, 10, 15, 20, 30], "hcp_sub100610_b1000": [6, 10, 15], "hcp_sub100610": [6, 10]}
N_VAL = 2


def fps_order(g: np.ndarray, seed: int = 42) -> list[int]:
    g = g / np.linalg.norm(g, axis=1, keepdims=True)
    order = [int(np.random.RandomState(seed).randint(len(g)))]
    mind = np.full(len(g), np.inf)
    while len(order) < len(g):
        ang = np.degrees(np.arccos(np.clip(np.abs(g @ g[order[-1]]), 0, 1)))
        mind = np.minimum(mind, ang)
        mind[order] = -1
        order.append(int(np.argmax(mind)))
    return order


def min_angle(g: np.ndarray) -> float:
    g = g / np.linalg.norm(g, axis=1, keepdims=True)
    c = np.abs(g @ g.T)
    np.fill_diagonal(c, 0)
    return float(np.degrees(np.arccos(np.clip(c.max(), 0, 1))))


def main() -> None:
    out = {}
    for subj, ns in PLAN.items():
        d = data_dir(subj)
        bvals = np.loadtxt(d / "dwmri.bval")
        bvecs = np.loadtxt(d / "dwmri.bvec")
        bvecs = bvecs.T if bvecs.shape[0] == 3 else bvecs
        diff = np.where(bvals >= B0_THR)[0]
        shells = sorted({nominal_shell(b) for b in bvals[diff]})
        orders = {}
        for sh in shells:
            vols = np.array([i for i in diff if nominal_shell(bvals[i]) == sh])
            orders[sh] = vols[fps_order(bvecs[vols])]
        out[subj] = {"shells": shells, "fps_order_all_volume_indices": {str(s): o.tolist() for s, o in orders.items()},
                     "tags": {}}
        for n in ns:
            tag = f"sp{n}"
            tr = np.sort(np.concatenate([o[:n] for o in orders.values()]))
            va = np.sort(np.concatenate([o[n:n + N_VAL] for o in orders.values()]))
            te = np.sort(np.concatenate([o[n + N_VAL:] for o in orders.values()]))
            assert len(set(tr) | set(va) | set(te)) == len(diff)
            for name, idx in (("train", tr), ("val", va), ("test", te)):
                (d / f"{name}_indices_{tag}.txt").write_text(",".join(str(int(i)) for i in idx) + "\n")
            info = {"n_train": len(tr), "n_val": len(va), "n_test": len(te), "per_shell": {}}
            for sh, o in orders.items():
                t = o[:n]
                info["per_shell"][str(sh)] = {
                    "train": t.tolist(), "val": o[n:n + N_VAL].tolist(),
                    "train_bvecs": bvecs[t].round(5).tolist(),
                    "train_min_pairwise_angle_deg": min_angle(bvecs[t])}
            out[subj]["tags"][tag] = info
            print(subj, tag, len(tr), len(va), len(te),
                  {s: round(v["train_min_pairwise_angle_deg"], 1) for s, v in info["per_shell"].items()})
    p = ROOT / "experiments/sparse_bench/sparse_splits.json"
    p.write_text(json.dumps(out, indent=1))
    print("wrote", p)


if __name__ == "__main__":
    main()
