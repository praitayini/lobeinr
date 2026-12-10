"""Fig 5: (a) fODF glyphs of a 7x7 crossing patch, (b) fixels of the 15x15 ROI, (c) SLF / AF / CST tracts, per method.

Columns: reference (full data), LobeINR (ours, = R2b), LobeINR - lobe layer (= TW40), INR-MSMT-CSD, MSMT-CSD.
(a) plots/fig5_glyphs.py: Fig 1 renderer (plots/fig12/glyphs.py) on the 7x7 window of the ROI with the most reference
    strong crossings; refit fODFs scaled to the reference WM l0; neutral glyphs, false-fixel lobes vermilion, missed
    2nd reference fibres dashed black. --glyphs mrview uses the mrview captures (plots/render_glyphs.sh) instead.
(b) Fixels = fod2fixel of each method's MSMT-CSD refit (eval/work/<S>/<T>/<M>/f2f_refit_default) and of the reference
    fODF, one coronal voxel slice (15x15 voxels, drawn in voxel axes; the HCP grids are oblique). Same colour code as (a)
    and Fig 1: matched fixels grey, false fixels (no reference fixel within 25 deg, fixel_val_v14.match) vermilion,
    missed 2nd reference fibres (score.py rec2, < 20 deg) dashed black; length proportional to AFD (normalised to the
    95th percentile AFD of the method in the ROI). The box marks the patch of (a). ROI centre: automatic = the WM voxel
    above the corpus callosum with the highest local density of reference voxels with >= 3 fixels (9^3 box), or --voxel.
(c) Glass-brain renders (orthographic, matplotlib): streamlines of tracking repeat 0 and of the reference tractogram
    assigned to the TractSeg reference bundle as score_tracks.py assigns them. SLF = SLF I + II + III (left) and AF
    (left) sagittal, CST (left) coronal, side by side per method; up to --nmax streamlines (seed 0), colour = local
    direction. Each panel: bundle TDI Dice (tracto.json, mean over repeats); reference: number of streamlines.
Usage: fig5.py [--subject S] [--setting sp6] [--methods r2b,tw40,inr_msmtcsd,msmt_csd] [--voxel i,j,k] [--glyphs fury|mrview]
"""
import argparse
import json
import os
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from matplotlib.collections import LineCollection
from scipy.ndimage import uniform_filter

from common import COLORS, LABELS, MP, plt, save

ROOT = Path(os.environ["ANGULAR_SR"])
BM = ROOT / "experiments/needlet_v14/b_midl"
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tractography"))
from ifod2_v14 import Tracks, bundle_masks  # noqa: E402

BUNDLES = [("SLF (left)", ["SLF_I_left", "SLF_II_left", "SLF_III_left"], "sag"), ("AF (left)", ["AF_left"], "sag"),
           ("CST (left)", ["CST_left"], "cor")]


def read_fixels(d: Path, shape):
    idx = np.asarray(nib.load(str(d / "index.nii")).dataobj)
    dirs = np.asarray(nib.load(str(d / "directions.nii")).dataobj, np.float32).reshape(-1, 3)
    afd = np.asarray(nib.load(str(d / "afd.nii")).dataobj, np.float32).reshape(-1)
    assert idx.shape[:3] == tuple(shape)
    return idx, dirs, afd


def pick_roi(S, wm, cnt, aff):
    cc = (cnt >= 3) & wm
    dens = uniform_filter(cc.astype(np.float32), 9)
    zc = int(np.argwhere(wm)[:, 2].mean())
    dens[..., : zc + 8] = 0           # superior to the corpus callosum body
    dens[~wm] = 0
    return np.unravel_index(int(np.argmax(dens)), dens.shape)


FALSE_RGB = (0.84, 0.37, 0.0)      # Okabe-Ito vermilion (= plots/fig12/glyphs.py)
MATCH_RGB = (0.45, 0.45, 0.45)
MISS_RGB = (0.05, 0.05, 0.05)


def fixel_status(ref, met, vox):
    """(false (V, F), missed (V,)) for the voxels vox, with the Fig 1 definitions (plots/fig12/extract.py)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent / "fig12"))
    from extract import match, missed_second, pad
    rD, rA = pad(*ref, vox)
    D, A = pad(*met, vox)
    mi, _ = match(rD, rA > 0, D, A > 0)
    used = np.zeros_like(A, bool)
    for v, f_ in zip(*np.nonzero(mi >= 0)):
        used[v, mi[v, f_]] = True
    miss, _ = missed_second(rD, rA, D, A)
    return D, A, (A > 0) & ~used, miss, rD


def glyph_panel(ax, fa, fx, ref, aff, c, half, is_ref, box=None):
    """Fixel sticks of one coronal voxel slice (voxel axes, i horizontal, k vertical)."""
    i0, j, k0 = c
    ii, kk = np.arange(i0 - half, i0 + half + 1), np.arange(k0 - half, k0 + half + 1)
    vx = float(np.linalg.norm(aff[:3, 0]))
    Rn = aff[:3, :3] / np.linalg.norm(aff[:3, :3], axis=0)
    sx = -1.0 if aff[0, 0] < 0 else 1.0
    ax.imshow(fa[ii[0]:ii[-1] + 1, j, kk[0]:kk[-1] + 1].T, cmap="gray", vmin=0, vmax=1, origin="lower", alpha=0.45,
              extent=(sx * ii[0] * vx - sx * vx / 2, sx * ii[-1] * vx + sx * vx / 2, kk[0] * vx - vx / 2, kk[-1] * vx + vx / 2))
    vox = np.array([(i, j, k) for k in kk for i in ii])
    D, A, false, miss, rD = fixel_status(ref, fx, vox)
    ref95 = np.percentile(A[A > 0], 95) if (A > 0).any() else 1.0
    segs, cols, dsegs = [], [], []
    for v, (i, _, k) in enumerate(vox):
        x0, z0 = sx * i * vx, k * vx
        for f in np.nonzero(A[v] > 0)[0]:
            d = Rn.T @ (D[v, f] / max(np.linalg.norm(D[v, f]), 1e-9))
            L = 0.5 * vx * min(A[v, f] / ref95, 1.2)
            segs.append([(x0 - L * sx * d[0], z0 - L * d[2]), (x0 + L * sx * d[0], z0 + L * d[2])])
            cols.append(MATCH_RGB if is_ref or not false[v, f] else FALSE_RGB)
        if not is_ref and miss[v]:
            d = Rn.T @ (rD[v, 1] / max(np.linalg.norm(rD[v, 1]), 1e-9))
            L = 0.47 * vx
            dsegs.append([(x0 - L * sx * d[0], z0 - L * d[2]), (x0 + L * sx * d[0], z0 + L * d[2])])
    ax.add_collection(LineCollection(segs, colors=cols, linewidths=1.0, capstyle="round"))
    if dsegs:
        ax.add_collection(LineCollection(dsegs, colors=[MISS_RGB], linewidths=0.6, linestyles=(0, (2, 1.5))))
    if box is not None:
        bi, bk, bh = box
        x0 = min(sx * (bi - bh), sx * (bi + bh)) * vx - vx / 2
        ax.add_patch(plt.Rectangle((x0, (bk - bh) * vx - vx / 2), (2 * bh + 1) * vx, (2 * bh + 1) * vx, fill=False, lw=0.7,
                                   ec="k", zorder=4))
    xs = sx * ii * vx
    ax.set_xlim(min(xs) - vx, max(xs) + vx)
    ax.set_ylim(kk[0] * vx - vx, kk[-1] * vx + vx)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def load_tracks(tck: Path, img):
    sl = nib.streamlines.load(str(tck)).streamlines
    T = Tracks.__new__(Tracks)
    T.off = np.asarray(sl._offsets, np.int64)
    T.len = np.asarray(sl._lengths, np.int64)
    pts = np.asarray(sl._data, np.float32)
    inv = np.linalg.inv(img.affine)
    ijk = np.rint(pts @ inv[:3, :3].T + inv[:3, 3]).astype(np.int32)
    shp = np.array(img.shape[:3])
    np.clip(ijk, 0, shp - 1, out=ijk)
    T.shape = tuple(shp)
    T.vid = np.ravel_multi_index(ijk.T, T.shape).astype(np.int64)
    T.start, T.end = T.vid[T.off], T.vid[T.off + T.len - 1]
    T.n = len(T.off)
    return T, pts


def tract_panel(ax, T, pts, Bm, names, view, brain, aff, nmax, title):
    """Orthographic glass-brain projection in VOXEL axes (scaled to mm): sagittal = (j, k), coronal = (-i, k)."""
    idx = np.unique(np.concatenate([T.assign(Bm[n]["b"], Bm[n]["e"], Bm[n]["mask_d"]) for n in names if n in Bm] or [np.array([], int)]))
    rng = np.random.default_rng(0)
    sel = rng.choice(idx, min(nmax, len(idx)), replace=False) if len(idx) else idx
    vx = float(np.linalg.norm(aff[:3, 0]))
    inv = np.linalg.inv(aff)
    sx = -1.0 if aff[0, 0] < 0 else 1.0
    if view == "sag":
        proj, h, hs = brain.max(axis=0).T.astype(float), 1, 1.0
    else:
        proj, h, hs = brain.max(axis=1).T.astype(float), 0, sx
    X = hs * np.arange(proj.shape[1]) * vx
    Z = np.arange(proj.shape[0]) * vx
    ax.contourf(X, Z, proj, levels=[0.5, 1.5], colors=["#e9e9e9"])
    lines, cols = [], []
    for s in sel:
        p = pts[T.off[s]:T.off[s] + T.len[s]]
        if len(p) < 2:
            continue
        v = (p @ inv[:3, :3].T + inv[:3, 3]) * vx
        d = np.abs(np.diff(p, axis=0))
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        q = np.stack([hs * v[:, h], v[:, 2]], 1)
        lines.append(np.stack([q[:-1], q[1:]], 1))
        cols.append(d)
    if lines:
        ax.add_collection(LineCollection(np.concatenate(lines), colors=np.concatenate(cols), linewidths=0.25, alpha=0.6, rasterized=True))
    ax.set_xlim(min(X[0], X[-1]), max(X[0], X[-1]))
    ax.set_ylim(Z[0], Z[-1])
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=7)
    return len(idx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", default="hcp_sub100610")
    ap.add_argument("--setting", default="sp6")
    ap.add_argument("--methods", default="r2b,tw40,inr_msmtcsd,msmt_csd")
    ap.add_argument("--voxel", default=None)
    ap.add_argument("--half", type=int, default=7)
    ap.add_argument("--nmax", type=int, default=800)
    ap.add_argument("--glyphs", default="fury", choices=["fury", "mrview"])
    ap.add_argument("--glyph-dir", default=None, help="mrview captures (--glyphs mrview); default plots/work/glyphs_<S>")
    ap.add_argument("--print-roi", action="store_true", help="print the ROI centre i,j,k and exit")
    ap.add_argument("--no-tracts", action="store_true")
    ap.add_argument("--only-tracts", action="store_true", help="appendix version: tract row (c) only")
    ap.add_argument("--out", default=None, help="output name (default fig5_<S>_<T>)")
    a = ap.parse_args()
    S, T = a.subject, a.setting
    R = ROOT / "data_v14" / S / "ref"
    wimg = nib.load(str(R / "wm_mask_fa02.nii.gz"))
    wm, aff = wimg.get_fdata() > 0, wimg.affine
    fa = np.nan_to_num(nib.load(str(R / "dti/fa.nii.gz")).get_fdata())
    meths = a.methods.split(",")
    rc = BM / "fiberscore/work" / S / "ref_fixels"
    src = {"reference": rc if (rc / "index.nii").exists() else MP / "eval/work/ref_fixels" / S}
    src.update({m: MP / "eval/work" / S / T / m / "f2f_refit_default" for m in meths})
    src = {k: v for k, v in src.items() if (v / "index.nii").exists()}
    sys.path.insert(0, str(Path(__file__).resolve().parent / "fig12"))
    from extract import read_fixels as rf3
    ref = rf3(src["reference"])
    c = tuple(int(x) for x in (a.voxel.split(",") if a.voxel else pick_roi(S, wm, ref[0][..., 0], aff)))
    if a.print_roi:
        print(f"{c[0]},{c[1]},{c[2]}")
        return
    cols = list(src)
    gj = MP / "plots/work" / f"fig5g_{S}.json"
    box = None
    if a.glyphs == "fury" and gj.exists():
        pc = json.loads(gj.read_text())["patch_centre"]
        box = (pc[0], pc[2], 3)
    W, n = 6.0, len(cols)
    cw = W / n
    if a.only_tracts:
        fig = plt.figure(figsize=(W, 0.62 * cw + 0.6))
        gs = fig.add_gridspec(3, n, height_ratios=[0.001, 0.001, 1], hspace=0.0, wspace=0.05, left=0.01, right=0.995, top=0.66, bottom=0.01)
    elif a.no_tracts:   # main-text version: glyphs + fixels only
        fig = plt.figure(figsize=(W, 2 * cw * 0.86 + 0.25))
        gs = fig.add_gridspec(2, n, hspace=0.04, wspace=0.05, left=0.06, right=0.995, top=0.9, bottom=0.01)
    else:
        fig = plt.figure(figsize=(W, 2 * cw + 0.62 * cw + 0.55))
        gs = fig.add_gridspec(3, n, height_ratios=[1, 1, 0.62], hspace=0.06, wspace=0.05, left=0.06, right=0.995, top=0.93, bottom=0.01)
    SHORT = {"reference": "Reference", "msmt_csd": "MSMT-CSD", "nesh": "NeSH", "nodf": "NODF", "inr_msmtcsd": "INR-MSMT-CSD",
             "shorepred": "SHOREPred†", "tw40": "LobeINR − lobe", "r2b": "LobeINR"}
    sys.path.insert(0, str(Path(__file__).resolve().parent / "fig12"))
    from style import METHOD as _SM   # paper palette (same as Figs 3, 4, 6)
    from style import LINE as _SL
    TCOL = dict(_SL)
    from matplotlib.image import imread
    info = {"subject": S, "setting": T, "roi_centre_voxel": [int(x) for x in c], "half": a.half, "columns": cols,
            "glyphs": a.glyphs, "patch": box}
    for j, m in enumerate(cols if not a.only_tracts else []):
        ax = fig.add_subplot(gs[0, j])
        png = (MP / "plots/work" / f"fig5g_{S}_{m}.png") if a.glyphs == "fury" else \
              (Path(a.glyph_dir) if a.glyph_dir else MP / "plots/work" / f"glyphs_{S}") / f"{m}_0000.png"
        if png.exists():
            ax.imshow(imread(str(png)))
        else:
            ax.text(0.5, 0.5, "glyphs pending", ha="center", va="center", transform=ax.transAxes, fontsize=6)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(SHORT.get(m, m) if n > 5 else LABELS.get(m, m), fontsize=7 if n > 5 else 7, color=TCOL.get(m, "k"), pad=2,
                     fontweight="bold" if m == "r2b" else "normal")
        if j == 0:
            ax.set_ylabel("(a) fODF", fontsize=7)
        ax2 = fig.add_subplot(gs[1, j])
        glyph_panel(ax2, fa, rf3(src[m]), ref, aff, c, a.half, m == "reference", box)
        if j == 0:
            ax2.set_ylabel("(b) fixels", fontsize=7)
    if not a.no_tracts:
        ts = ROOT / "results_v14/eval/ref_v14/tractseg" / S / "reference"
        ts = ts if ts.exists() else MP / "tracto/work/tractseg" / S / "reference"
        Bm = bundle_masks(ts)
        brain = nib.load(str(R / "mask_input_std.nii.gz")).get_fdata() > 0
        img = nib.load(str(R / "wm_mask_fa02.nii.gz"))
        for j, m in enumerate(cols):
            cell = gs[2, j].subgridspec(1, 3, wspace=0.02)
            axs3 = [fig.add_subplot(cell[0, r]) for r in range(3)]
            if m == "reference":
                tck = BM / "idea2/tracto/ifod2" / S / "reference_500000/tracks.tck"
                tck = tck if tck.exists() else MP / "tracto/reference" / S / "reference_500000/tracks.tck"
            else:
                tck = MP / "tracto/work" / S / T / m / "tracks_500000_r0.tck"
            if not tck.exists():
                for ax in axs3:
                    ax.axis("off")
                axs3[1].text(0.5, 0.5, "tracking\npending", ha="center", va="center", transform=axs3[1].transAxes, fontsize=5.5)
                continue
            Tr, pts = load_tracks(tck, img)
            tj = MP / "results" / S / T / m / "tracto.json"
            per = json.loads(tj.read_text()).get("tdi_dice_per_bundle", {}) if tj.exists() else {}
            for r, (lab, names, view) in enumerate(BUNDLES):
                dice = [per[x] for x in names if x in per]
                nn = tract_panel(axs3[r], Tr, pts, Bm, names, view, brain, aff, a.nmax, "")
                short = lab.split()[0]
                txt = f"{short}\nn={nn}" if m == "reference" else (f"{short}\nDice {np.mean(dice):.2f}" if dice else f"{short}\nDice -")
                axs3[r].set_title(txt, fontsize=6.0 if a.only_tracts else 4.5, pad=0.5, linespacing=0.9)
            if a.only_tracts and m != "__":
                axs3[1].text(0.5, 2.15, SHORT.get(m, m), transform=axs3[1].transAxes, ha="center", fontsize=7, color=TCOL.get(m, "k"),
                             fontweight="bold" if m == "r2b" else "normal")
                info.setdefault("tracts", {}).setdefault(m, {})[lab] = {"n_assigned": int(nn), "tdi_dice": float(np.mean(dice)) if dice else None}
            del Tr, pts
            if j == 0:
                axs3[0].text(-0.15, 0.5, ("(a)" if a.only_tracts else "(c) tracts"), transform=axs3[0].transAxes, rotation=90, ha="right", va="center", fontsize=7)
    plt.rcParams["savefig.dpi"] = 400  # dpi of the rasterized streamline layer; text and axes stay vector
    save(fig, a.out or f"fig5_{S}_{T}")
    (MP / "plots/out" / f"fig5_{S}_{T}.json").write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
