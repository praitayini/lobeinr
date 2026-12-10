"""(select_worst.py, derived from select_window.py) Also saves the per-voxel LobeINR - INR-MSMT-CSD false-fixel map of the slice and the
"worst" window: the >= 30-crossing 15x15 window with the HIGHEST LobeINR - INR-MSMT-CSD false fixels per WM voxel.
Region rule for Figs 4/5 (one subject, fixed in advance): on coronal slice j of subject S, slide a 15x15 window over the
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
H, MINX = 7, 30
METHODS = ["msmt_csd", "nesh", "nodf", "inr_msmtcsd", "shorepred", "tw40", "r2b", "a2ll", "a2"]
OURS = "a2"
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
        key = (abs(d - target), -int(cross2[w].sum()))
        if best is None or key < best[0]:
            best = (key, ci, ck, float(d), int(n), int(cross2[w].sum()))
worst = None
for ci_ in range(H, nx - H):
    for ck_ in range(H, nz - H):
        w_ = (slice(ci_ - H, ci_ + H + 1), slice(ck_ - H, ck_ + H + 1))
        if cross2[w_].sum() < MINX:
            continue
        d_ = (F[OURS][w_].sum() - F["inr_msmtcsd"][w_].sum()) / wm2[w_].sum()
        if worst is None or d_ > worst[0]:
            worst = (float(d_), int(ci_), int(ck_))
np.savez(Path(os.environ["FIGS_WORK"]) / "work" / f"falsediff_{S}.npz", diff=(F[OURS] - F["inr_msmtcsd"]).astype(np.float32), wm=wm2, cross=cross2)
_, ci, ck, d, n, nc = best
w = (slice(ci - H, ci + H + 1), slice(ck - H, ck + H + 1))
p = (slice(ci - 3, ci + 4), slice(ck - 3, ck + 4))
info = {"subject": S, "slice_j": j0, "rule": "15x15 window, >= 30 reference crossing voxels, INR-MSMT-CSD minus LobeINR false fixels per WM voxel closest to the subject's whole-WM difference",
        "candidates": cands, "centre_ijk": [int(ci), j0, int(ck)], "subject_whole_wm_diff": target, "window_diff": d,
        "window_wm_voxels": n, "window_ref_crossings": nc,
        "window_counts": {m: {"false": int(F[m][w].sum()), "missed": int(Mi[m][w].sum())} for m in METHODS},
        "patch7_note": "false / missed counts in the central 7x7 patch of this window (patch7_counts)", "patch7_counts": {m: {"false": int(F[m][p].sum()), "missed": int(Mi[m][p].sum())} for m in METHODS},
        "patch7_ref_crossings": int(cross2[p].sum())}
wi, wk = worst[1], worst[2]
ww = (slice(wi - H, wi + H + 1), slice(wk - H, wk + H + 1)); pp = (slice(wi - 3, wi + 4), slice(wk - 3, wk + 4))
info["worst"] = {"rule": "15x15 window, >= 30 reference crossing voxels, highest LobeINR minus INR-MSMT-CSD false fixels per WM voxel",
                 "centre_ijk": [wi, j0, wk], "window_diff": worst[0], "window_ref_crossings": int(cross2[ww].sum()),
                 "window_counts": {m: {"false": int(F[m][ww].sum()), "missed": int(Mi[m][ww].sum())} for m in METHODS},
                 "patch7_note": "false / missed counts in the central 7x7 patch of this window (patch7_counts)", "patch7_counts": {m: {"false": int(F[m][pp].sum()), "missed": int(Mi[m][pp].sum())} for m in METHODS},
                 "patch7_ref_crossings": int(cross2[pp].sum())}
# 7x7 sub-patch inside the worst window with the largest LobeINR minus INR-MSMT-CSD false fixels (sum; ties: nearest the
# window centre), as recorded in the paper's region json ("patch_rule")
dsum = (F[OURS] - F["inr_msmtcsd"]).astype(float)
bp = None
for oi in range(-(H - 3), H - 3 + 1):
    for ok in range(-(H - 3), H - 3 + 1):
        pi_, pk_ = wi + oi, wk + ok
        v = float(dsum[pi_ - 3:pi_ + 4, pk_ - 3:pk_ + 4].sum())
        key = (-v, oi * oi + ok * ok)
        if bp is None or key < bp[0]:
            bp = (key, pi_, pk_, v)
_, pi_, pk_, v = bp
pp = (slice(pi_ - 3, pi_ + 4), slice(pk_ - 3, pk_ + 4))
info["worst"].update({"patch_centre_ijk": [int(pi_), j0, int(pk_)], "patch_rule": "7x7 sub-patch inside the worst window with the largest LobeINR minus INR-MSMT-CSD false fixels",
                      "patch_diff_sum": v, "patch7_counts": {m: {"false": int(F[m][pp].sum()), "missed": int(Mi[m][pp].sum())} for m in METHODS},
                      "patch7_ref_crossings": int(cross2[pp].sum()), "patch7_note": "patch7_counts: counts in the 7x7 sub-patch at patch_centre_ijk"})
(Path(os.environ["FIGS_WORK"]) / "work" / f"region_{S}.json").write_text(json.dumps(info, indent=1))
print(json.dumps(info, indent=1))
