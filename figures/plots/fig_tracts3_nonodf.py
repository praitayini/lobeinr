"""Fig 12 without NODF and without zooms: one row per tract (left SLF = SLF I+II+III, left AF, left CST), one column per method
(Reference, then MSMT, NeSH, SP, INR, LobeINR variants). Each cell: glass-brain render in the tract's natural view (SLF/AF
sagittal, CST coronal; streamlines coloured by direction on light grey), Dice to the reference bundle under it (tracto_final.json,
mean over the tract's bundles). Same tracking, bundle masks and data as fig_tracts3_a2.py. Usage: fig_tracts3_nonodf.py [S]
-> plots/out_nonodf/fig_tracts3_a2_<S>.{png,pdf}
"""
import json
import os
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from matplotlib.collections import LineCollection

sys.path.insert(0, str(Path(__file__).resolve().parent / "fig12"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import HEAD  # noqa: E402
import heros_nonodf as H  # noqa: E402
from common import MP, load, plt, save  # noqa: E402
import fig5  # noqa: E402

FS = float(os.environ.get("FSV", 7.0))
plt.rcParams.update(dict(H.RC, **{"font.size": FS}))
S = sys.argv[1] if len(sys.argv) > 1 else "hcp_sub102816"
T = "sp6"
TRACTS = [("SLF (left)", ["SLF_I_left", "SLF_II_left", "SLF_III_left"], "sag"), ("AF (left)", ["AF_left"], "sag"), ("CST (left)", ["CST_left"], "cor")]
COLS = ["reference", "msmt_csd", "nesh", "shorepred", "inr_msmtcsd", "a2ll", "r2b", "a2"]   # paper method order
LAB = {"reference": "Reference", "msmt_csd": "MSMT-CSD", "nesh": "NeSH", "shorepred": "SHOREPred", "inr_msmtcsd": "INR-MSMT-CSD",
       "a2ll": "LobeINR −\nlobe layer", "r2b": "LobeINR\n(fixed)", "a2": "LobeINR"}
HEAD = dict(HEAD, r2b="#2f8a8a")
MPR = Path(os.environ["MP"])
NMAX = 1200
R = Path(os.environ["DATA_ROOT"]) / "data_v14" / S / "ref"   # as tracto/score_tracks.py
img = nib.load(str(R / "wm_mask_fa02.nii.gz")); aff = img.affine; inv = np.linalg.inv(aff)
brain = nib.load(str(R / "mask_input_std.nii.gz")).get_fdata() > 0
ts = MPR / "tracto/work/tractseg" / S / "reference"   # the reference TractSeg of the final scoring
Bm = fig5.bundle_masks(ts)
shp = img.shape[:3]


def tck_of(m):
    return MPR / "tracto/work_final" / S / ("reference" if m == "reference" else f"{T}/{m}") / "tracks.tck"


cols = [m for m in COLS if tck_of(m).exists() and (m == "reference" or (MP / "results" / S / T / m / "tracto_final.json").exists())]
AX = {"sag": (1, 2), "cor": (0, 2)}           # projected voxel axes (horizontal, vertical)
D = {}
for m in cols:
    Tr, pts = fig5.load_tracks(tck_of(m), img)
    for tn, names, view in TRACTS:
        idx = np.unique(np.concatenate([Tr.assign(Bm[b]["b"], Bm[b]["e"], Bm[b]["mask_d"]) for b in names if b in Bm]))
        h, v = AX[view]
        sel = np.random.default_rng(0).choice(idx, min(NMAX, len(idx)), replace=False) if len(idx) else idx
        segs, cc = [], []
        for s in sel:
            p = pts[Tr.off[s]:Tr.off[s] + Tr.len[s]]
            if len(p) < 2:
                continue
            qq = p @ inv[:3, :3].T + inv[:3, 3]
            d = np.abs(np.diff(p, axis=0)); d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
            segs.append(np.stack([qq[:-1][:, [h, v]], qq[1:][:, [h, v]]], 1)); cc.append(d)
        D[(m, tn)] = dict(segs=np.concatenate(segs) if segs else np.zeros((0, 2, 2)), cols=np.concatenate(cc) if cc else np.zeros((0, 3)), n=len(idx))
    print("loaded", m, flush=True)

# crop each view to the brain's bounding box (+2 voxels); row heights follow its aspect so all cells share one column width
BB = {}
for tn, _, view in TRACTS:
    h, v = AX[view]
    pr = brain.any(axis=3 - h - v)
    ii, kk = np.where(pr)
    BB[tn] = (max(ii.min() - 2, 0), min(ii.max() + 2, shp[h] - 1), max(kk.min() - 2, 0), min(kk.max() + 2, shp[v] - 1))
asp = {tn: (BB[tn][3] - BB[tn][2]) / (BB[tn][1] - BB[tn][0]) for tn, _, _ in TRACTS}
W, LM, TM, GAPH, GAPW = 6.0, 0.42, 0.34, 0.20, 0.03
cw = (W - LM - GAPW * (len(cols) - 1)) / len(cols)
rh = [cw * asp[tn] for tn, _, _ in TRACTS]
Ht = TM + sum(rh) + GAPH * len(TRACTS)
fig = plt.figure(figsize=(W, Ht))
info = {"layout": "rows = tracts, columns = methods", "rows": [t[0] for t in TRACTS], "cols": cols, "dice": {}}
y = Ht - TM
for r, (tn, names, view) in enumerate(TRACTS):
    h, v = AX[view]
    y -= rh[r]
    proj = brain.max(axis=3 - h - v).astype(float)
    if (h, v) == (1, 2):
        proj = brain.max(axis=0).astype(float)
    flip = view == "cor" and aff[0, 0] < 0
    for c, m in enumerate(cols):
        x = LM + c * (cw + GAPW)
        ax = fig.add_axes([x / W, y / Ht, cw / W, rh[r] / Ht])
        dd = D[(m, tn)]
        ax.contourf(np.arange(shp[h]), np.arange(shp[v]), proj.T, levels=[0.5, 1.5], colors=["#ececec"])
        ax.add_collection(LineCollection(dd["segs"], colors=dd["cols"], linewidths=0.25, alpha=0.7, rasterized=True))
        i0, i1, k0, k1 = BB[tn]
        ax.set_xlim((i1, i0) if flip else (i0, i1)); ax.set_ylim(k0, k1)
        ax.set_aspect("equal"); ax.axis("off")
        if m != "reference":
            per = (load(S, T, m, "tracto_final") or {}).get("tdi_dice_per_bundle", {})
            dice = [per[b] for b in names if b in per]
            ax.text(0.5, -0.02, f"Dice {np.mean(dice):.2f}" if dice else "Dice –", transform=ax.transAxes, ha="center", va="top", fontsize=FS)
            info["dice"].setdefault(m, {})[tn] = float(np.mean(dice)) if dice else None
        if r == 0:
            fig.text((x + cw / 2) / W, (Ht - 0.04) / Ht, LAB[m], ha="center", va="top", fontsize=FS, color=HEAD.get(m, "#333"),
                     fontweight="bold" if m == "a2" else "normal", linespacing=0.95)
    fig.text((LM - 0.06) / W, (y + rh[r] / 2) / Ht, tn.replace(" ", "\n"), ha="right", va="center", fontsize=FS, color="black", linespacing=0.95)
    y -= GAPH
save(fig, f"fig_tracts3_a2_{S}")
(H.common.OUT / f"fig_tracts3_a2_{S}.json").write_text(json.dumps(info, indent=1))
print(json.dumps(info), "size in", W, Ht)
