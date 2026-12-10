"""Region rule for Figs 4/5 (one subject, fixed in advance): on coronal slice j of subject S, slide a 15x15 window over the
slice; keep windows with >= 30 reference crossing voxels (WM voxels with >= 2 reference fixels); in each, compute
(INR-MSMT-CSD false fixels - LobeINR false fixels) per WM voxel; pick the window whose difference is closest to the
subject's own whole-WM difference (metrics.json summary wm_false, INR minus LobeINR). Glyph patch = central 7x7.
False fixel / missed weak second fibre: plots/fig12/extract.py definitions (as in Fig 5).
Usage: select_window.py [S] [j]  -> plots/work/region_<S>.json
"""
import json
import os
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

MP = Path(os.environ["MP"])
sys.path.insert(0, str(Path(__file__).resolve().parent / "fig12"))
from extract import BM, ROOT, match, missed_second, pad, read_fixels  # noqa: E402

S = sys.argv[1] if len(sys.argv) > 1 else "hcp_sub102816"
j0 = int(sys.argv[2]) if len(sys.argv) > 2 else 87
H = int(sys.argv[3]) if len(sys.argv) > 3 else 7          # half-width: 7 -> 15x15, 5 -> 11x11
MINX = int(sys.argv[4]) if len(sys.argv) > 4 else 30      # min reference crossing voxels in the window
METHODS = ["msmt_csd", "nesh", "nodf", "inr_msmtcsd", "shorepred", "tw40", "r2b", "a2ll", "a2"]
OURS = "a2"
FORCE = os.environ.get("FORCE_CENTRE")   # "i,k": report this window instead of searching (original Fig 4 window)
R = ROOT / "data_v14" / S / "ref"
wm = nib.load(str(R / "wm_mask_fa02.nii.gz")).get_fdata() > 0
nx, _, nz = wm.shape
ii, kk = np.meshgrid(np.arange(nx), np.arange(nz), indexing="ij")
vox = np.stack([ii.ravel(), np.full(ii.size, j0), kk.ravel()], 1)
rc = BM / "fiberscore/work" / S / "ref_fixels"
rc = rc if (rc / "index.nii").exists() else MP / "eval/work/ref_fixels" / S
rD, rA = pad(*read_fixels(rc), vox)
wm2 = wm[vox[:, 0], vox[:, 1], vox[:, 2]].reshape(nx, nz)
cross2 = (((rA > 0).sum(1) >= 2).reshape(nx, nz)) & wm2
F, Mi = {}, {}
for m in METHODS:
    D, A = pad(*read_fixels(MP / "eval/work" / S / "sp6" / m / "f2f_refit_default"), vox)
    mi, _ = match(rD, rA > 0, D, A > 0)
    used = np.zeros_like(A, bool)
    for v, f_ in zip(*np.nonzero(mi >= 0)):
        used[v, mi[v, f_]] = True
    F[m] = (((A > 0) & ~used).sum(1)).reshape(nx, nz) * wm2
    miss, _ = missed_second(rD, rA, D, A)
    Mi[m] = np.asarray(miss).reshape(nx, nz) * wm2


def summ(m):
    return json.loads((MP / "results" / S / "sp6" / m / "metrics.json").read_text())["summary"]["wm_false"]


target = summ("inr_msmtcsd") - summ(OURS)
best, cands = None, 0
for ci in range(H, nx - H):
    for ck in range(H, nz - H):
        w = (slice(ci - H, ci + H + 1), slice(ck - H, ck + H + 1))
        if cross2[w].sum() < MINX:
            continue
        n = wm2[w].sum()
        d = (F["inr_msmtcsd"][w].sum() - F[OURS][w].sum()) / n
        cands += 1
        if FORCE and (ci, ck) != tuple(int(x) for x in FORCE.split(",")):
            continue
        key = (abs(d - target), -int(cross2[w].sum()))
        if best is None or key < best[0]:
            best = (key, ci, ck, float(d), int(n), int(cross2[w].sum()))
_, ci, ck, d, n, nc = best
w = (slice(ci - H, ci + H + 1), slice(ck - H, ck + H + 1))
p = w   # counts reported for the whole window
info = {"subject": S, "slice_j": j0, "rule": "15x15 window, >= 30 reference crossing voxels, INR-MSMT-CSD minus LobeINR false fixels per WM voxel closest to the subject's whole-WM difference",
        "candidates": cands, "centre_ijk": [int(ci), j0, int(ck)], "subject_whole_wm_diff": target, "window_diff": d,
        "window_wm_voxels": n, "window_ref_crossings": nc,
        "window_counts": {m: {"false": int(F[m][w].sum()), "missed": int(Mi[m][w].sum())} for m in METHODS},
        "patch7_note": "false / missed counts in the central 7x7 patch of this window (patch7_counts)", "patch7_counts": {m: {"false": int(F[m][p].sum()), "missed": int(Mi[m][p].sum())} for m in METHODS},
        "patch7_ref_crossings": int(cross2[p].sum())}
info["rule"] = ("FORCED original centre; " if FORCE else "") + f"{2 * H + 1}x{2 * H + 1} window, >= {MINX} reference crossing voxels, INR-MSMT-CSD minus LobeINR false fixels per WM voxel closest to the subject's whole-WM difference"
(Path(os.environ["FIGS_WORK"]) / "work" / (f"region_{S}.json" if H == 7 else f"region{2 * H + 1}_{S}.json" if not FORCE else f"region{2 * H + 1}orig_{S}.json")).write_text(json.dumps(info, indent=1))
print(json.dumps(info, indent=1))
