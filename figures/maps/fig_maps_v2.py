"""v2 of fig_maps.py (top block of the appendix maps figure): only the b=3000, FA and |dMD| rows (|dFA| and V1 error are
in Fig 4a-b), same panel size and margins in inches, row headings and column titles black, all text TeX Gyre Heros.
Writes only to figs_n10/out_mocks3/. Stacked with fig_maps_merged_bottom_v2.py by merge_maps_v2.py.

Fig 4 (qualitative signal + scalar maps): one held-out subject, one coronal slice through the Fig 5 crossing ROI.
Columns: reference + methods. Rows: attenuation at one withheld b=3000 direction (measured for the reference column),
FA, |dFA| vs reference, |dMD| vs reference. DTI maps are the scorer's own (eval/work/<S>/sp6/<M>/dti, WLS on b0 + b~1000
of each prediction; reference = eval/work/score/common/<S>/ref_dti_floor). Box: the Fig 5 ROI (15x15) around --voxel.
Usage: fig_maps.py [--subject hcp_sub102816] [--voxel 51,87,71]
"""
import argparse
import os
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "fig12"))
from style import LINE as _LINE  # noqa: E402
from style import GREY, HEAD, METHOD  # noqa: E402

from common import MP, nodf_ok, plt, save  # noqa: E402
import style as _style  # noqa: E402

from matplotlib import font_manager as _fm  # noqa: E402
for _f in ("texgyreheros-regular.otf", "texgyreheros-bold.otf"):   # loaded from figures/plots/fonts only, not installed
    _fm.fontManager.addfont(str(Path(__file__).resolve().parents[1] / "plots/fonts" / _f))
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["TeX Gyre Heros", "Nimbus Sans", "DejaVu Sans"],
                     "pdf.fonttype": 42, "ps.fonttype": 42, "text.hinting": "no_hinting"})
ROWFS = float(os.environ.get("ROWFS", 8.5))   # row / panel headings at the Fig 3 panel-title size
OUTM = Path(os.environ.get("OUTDIR", os.environ["FIGS_WORK"] + "/out_mocks3"))

import os as _os
import matplotlib as _mpl
FS = float(_os.environ.get('FSV', 7.2))   # every label at FS: >= 7 pt at the print width
_mpl.rcParams.update({'font.size': FS, 'xtick.labelsize': FS, 'ytick.labelsize': FS, 'legend.fontsize': FS, 'axes.titlesize': FS, 'axes.labelsize': FS})
COLS = ["msmt_csd", "nesh", "shorepred", "inr_msmtcsd", "a2ll", "a2"]   # NODF not shown (appendix text only)
EXTRA = ["r2b"]   # LobeINR (fixed): hotspot numbers only, not drawn
LAB = {"reference": "Reference", "msmt_csd": "MSMT-CSD", "nesh": "NeSH", "nodf": "NODF", "inr_msmtcsd": "INR-\nMSMT-CSD",
       "shorepred": "SHOREPred", "a2ll": "LobeINR\n− lobe layer", "a2": "LobeINR"}


ERR = plt.get_cmap("magma").copy()
ERR.set_bad("#dcdcdc")


def L(p):
    return np.asarray(nib.load(str(p)).dataobj, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", default="hcp_sub102816")
    ap.add_argument("--voxel", default="51,87,71")
    ap.add_argument("--half", type=int, default=7)
    ap.add_argument("--patch-rows", action="store_true", help="add the whole-slice glyph overview, zoom lines and the 7x7 glyph / fixel rows")
    a = ap.parse_args()
    S, T = a.subject, "sp6"
    i0, j0, k0 = (int(x) for x in a.voxel.split(","))
    D = MP / "data" / S / "staged" / T
    meas = nib.load(str(D / "dwmri.nii.gz"))
    bval = np.loadtxt(D / "dwmri.bval")
    test = [int(x) for x in (D / "test_indices_sp6.txt").read_text().replace("\n", ",").split(",") if x.strip()]
    vol = [t for t in test if abs(bval[t] - 3000) < 100][0]
    b0 = np.where(bval < 50)[0]
    mask = L(MP / "eval/work/score/common" / S / "signal_mask.nii.gz")[:, j0, :] > 0
    M3 = np.asarray(meas.dataobj[:, j0, :, :], dtype=np.float32)
    s0 = np.maximum(M3[..., b0].mean(-1), 50)
    att = {"reference": M3[..., vol] / s0}
    cols = [c for c in COLS if c != "nodf" or nodf_ok(S, T)]
    for m in cols:
        P = nib.load(str(MP / "runs" / S / T / m / "predicted_full.nii.gz"))
        att[m] = np.asarray(P.dataobj[:, j0, :, vol], dtype=np.float32) / s0
    W = MP / "eval/work" / S / T
    R = MP / "eval/work/score/common" / S / "ref_dti_floor"
    fa = {"reference": L(R / "fa.nii.gz")[:, j0, :]}
    v1 = {"reference": L(R / "v1.nii.gz")[:, j0, :, :]}
    md = {"reference": L(R / "md.nii.gz")[:, j0, :]}
    for m in cols + EXTRA:
        fa[m] = L(W / m / "dti/fa.nii.gz")[:, j0, :]
        md[m] = L(W / m / "dti/md.nii.gz")[:, j0, :]
        v1[m] = L(W / m / "dti/v1.nii.gz")[:, j0, :, :]
    ii, kk = np.nonzero(mask)
    k_hot = int(kk.min() + 0.40 * (kk.max() - kk.min()))         # hotspot search: upper 60% of the slice (crossing region)
    g = 2                                                          # display: whole brain-mask box + 2-voxel margin
    sl = (slice(max(ii.min() - g, 0), min(ii.max() + 1 + g, mask.shape[0])), slice(max(kk.min() - g, 0), min(kk.max() + 1 + g, mask.shape[1])))
    allc = ["reference"] + cols
    rows = ["b=3000", "FA", "|ΔFA|", "|ΔMD|", "V1 err."]
    nC = len(allc)
    w = 6.0
    asp = (sl[1].stop - sl[1].start) / (sl[0].stop - sl[0].start)
    pw = (w - 0.45) / nC
    KEEP = [0, 1, 3]                  # b=3000, FA, |dMD|
    NR = len(KEEP)
    if a.patch_rows:
        OV = 1.55                                  # overview strip height (in)
        hr = [pw * asp] * NR + [0.12, OV, 0.18, pw, 0.16, pw]
        Hin = sum(hr) + 0.55
        fig = plt.figure(figsize=(w, Hin))
        gsx = fig.add_gridspec(len(hr), nC, height_ratios=hr, wspace=0.03, hspace=0.06, left=0.05, right=0.995,
                               top=1 - 0.32 / Hin, bottom=0.2 / Hin)
        axs = np.array([[fig.add_subplot(gsx[r, c]) for c in range(nC)] for r in range(NR)])
    else:
        H5 = 5 * pw * asp + 0.3                                  # height of the 5-row figure; margins kept in inches
        hax = 0.89 * H5 / (5 + 4 * 0.06)
        Hin = hax * (NR + (NR - 1) * 0.06) + 0.11 * H5
        fig, axs = plt.subplots(NR, nC, figsize=(w, Hin), gridspec_kw=dict(wspace=0.03, hspace=0.06), squeeze=False)
        fig.subplots_adjust(left=0.05, right=0.995, top=1 - 0.1 * H5 / Hin, bottom=0.01 * H5 / Hin)
    box_i, box_k = i0 - sl[0].start, k0 - sl[1].start
    info = {"subject": S, "slice_j": j0, "withheld_volume": vol, "box_centre_ik": [i0, k0], "half": a.half, "box_mean": {}}
    roi = np.zeros_like(mask)
    roi[i0 - a.half:i0 + a.half + 1, k0 - a.half:k0 + a.half + 1] = True
    roi &= mask
    from scipy.ndimage import uniform_filter
    wmr = mask & (fa["reference"] > 0.2)

    def hot(err):   # err: dict method -> 2D map; returns (i, k) of the largest baseline-minus-ours 5x5 mean (in WM)
        base = np.nanmean([err[m] for m in ("msmt_csd", "nesh", "inr_msmtcsd") if m in err], 0)
        d = np.where(wmr, np.nan_to_num(base) - np.nan_to_num(err["a2"]), 0)
        sm = uniform_filter(d, 5)
        sm[:, :k_hot] = -np.inf
        i, k = np.unravel_index(np.argmax(sm), sm.shape)
        return int(i), int(k), float(sm[i, k])
    efa = {m: np.abs(fa[m] - fa["reference"]) for m in cols + EXTRA}
    ev1 = {}
    for m in cols + EXTRA:
        cosv = np.abs((v1[m] * v1["reference"]).sum(-1)) / np.maximum(np.linalg.norm(v1[m], axis=-1) * np.linalg.norm(v1["reference"], axis=-1), 1e-9)
        ev1[m] = np.where(wmr, np.degrees(np.arccos(np.clip(cosv, 0, 1))), np.nan)
    HS = {2: hot(efa), 4: hot(ev1)}
    info["hotspots"] = {}
    for r, (hi, hk, dv) in HS.items():
        e = efa if r == 2 else ev1
        info["hotspots"]["dfa" if r == 2 else "dv1"] = {"ik": [hi, hk], "baseline_minus_ours_5x5": dv,
            "means_5x5": {m: float(np.nanmean(e[m][max(hi - 2, 0):hi + 3, max(hk - 2, 0):hk + 3])) for m in cols + EXTRA}}
    for c, m in enumerate(allc):
        dfa = np.abs(fa[m] - fa["reference"]) if m != "reference" else None
        dmd = 1e3 * np.abs(md[m] - md["reference"]) if m != "reference" else None
        dv1 = None
        if m != "reference":
            cosv = np.abs((v1[m] * v1["reference"]).sum(-1)) / np.maximum(np.linalg.norm(v1[m], axis=-1) * np.linalg.norm(v1["reference"], axis=-1), 1e-9)
            dv1 = np.where(fa["reference"] > 0.2, np.degrees(np.arccos(np.clip(cosv, 0, 1))), np.nan)
        spec = ((att[m], dict(cmap="gray", vmin=0, vmax=0.35)), (fa[m], dict(cmap="gray", vmin=0, vmax=0.9)),
                (dfa, dict(cmap=ERR, vmin=0, vmax=0.25)), (dmd, dict(cmap=ERR, vmin=0, vmax=0.3)), (dv1, dict(cmap=ERR, vmin=0, vmax=45)))
        for r_, r in enumerate(KEEP):   # r = row index of the 5-row figure (keys of HS and of the number rows)
            img, kw = spec[r]
            ax = axs[r_, c]
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if c == 0:
                ax.set_ylabel(rows[r], fontsize=ROWFS, color="black", labelpad=2)
            if img is None:   # reference column of an error row: colour bar instead
                import matplotlib as mpl
                cax = ax.inset_axes([0.42, 0.12, 0.08, 0.76])
                cb = fig.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(kw["vmin"], kw["vmax"]), cmap=kw["cmap"]), cax=cax)
                cb.ax.tick_params(labelsize=FS, length=1.5, width=0.4, pad=1)
                cb.outline.set_linewidth(0.3)
                continue
            im = np.where(mask, img, np.nan)[sl]
            cm = kw.pop("cmap"); cm = plt.get_cmap(cm).copy() if isinstance(cm, str) else cm; cm.set_bad("#dcdcdc" if r >= 2 else "white")
            ax.imshow(im.T, origin="lower", interpolation="nearest", cmap=cm, **kw)
            ax.add_patch(plt.Rectangle((box_i - a.half - 0.5, box_k - a.half - 0.5), 2 * a.half + 1, 2 * a.half + 1, fill=False,
                                       lw=0.6, ec="#33a0ff"))
            if r in HS:
                hi, hk, _ = HS[r]
                xa, ya = hi - sl[0].start, hk - sl[1].start
                ax.annotate("", xy=(xa, ya), xytext=(xa - 16, ya - 16), arrowprops=dict(arrowstyle="-|>", color="#33d6ff", lw=1.3,
                            mutation_scale=9), annotation_clip=False)
            if r >= 2:
                wm = mask & (fa["reference"] > 0.2)
                v = {2: dfa, 3: dmd, 4: dv1}[r]
                ax.text(0.99, 0.02, (f"{np.nanmean(v[wm]):.1f}°" if r == 4 else f"{np.nanmean(v[wm]):.3f}"), transform=ax.transAxes, fontsize=FS, color="k", va="bottom",
                        ha="right", bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.8))
                key = {2: "dfa", 3: "dmd", 4: "dv1"}[r]
                info["box_mean"].setdefault(m, {})[key] = float(np.nanmean(v[roi]))
                info["box_mean"][m]["wm_" + key] = float(np.nanmean(v[wm]))
            if r == 0:
                ax.set_title(LAB[m], fontsize=FS, color="black",
                             fontweight="bold" if m == "a2" else "normal", pad=2)
    if a.patch_rows:
        from matplotlib.patches import ConnectionPatch
        qc = json.loads((Path(os.environ["FIGS_WORK"]) / "work" / f"qual_{S}.json").read_text())["counts"]
        ovj = json.loads((Path(os.environ["FIGS_WORK"]) / "work" / f"qual_{S}_overview.json").read_text())
        ov = plt.imread(Path(os.environ["FIGS_WORK"]) / "work" / f"qual_{S}_overview.png")
        axo = fig.add_subplot(gsx[NR + 1, 1:nC - 1])
        axo.imshow(ov); axo.set_axis_off()
        Hpx, Wpx = ov.shape[:2]
        nk = ovj["k1"] - ovj["k0"] + 1
        sc_ = Hpx / nk

        def px(ii_, kk_):
            return Wpx / 2 + (ii_ - (ovj["i0"] + ovj["i1"]) / 2) * sc_, Hpx / 2 - (kk_ - (ovj["k0"] + ovj["k1"]) / 2) * sc_
        x0, y1 = px(i0 - 3.5, k0 - 3.5); x1, y0 = px(i0 + 3.5, k0 + 3.5)
        axo.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="white", lw=1.0))
        axo.text(0.0, 1.02, "(f) reference fODFs, whole slice", transform=axo.transAxes, fontsize=FS, color=GREY, va="bottom")
        gl, fx = [], []
        for c, m in enumerate(allc):
            for r, kind, store in ((NR + 3, "glyph", gl), (NR + 5, "fixel", fx)):
                ax = fig.add_subplot(gsx[r, c]); ax.set_xticks([]); ax.set_yticks([])
                for s_ in ax.spines.values():
                    s_.set_visible(False)
                ax.imshow(plt.imread(Path(os.environ["FIGS_WORK"]) / "work" / f"qual_{S}_{kind}_{m}.png"))
                store.append(ax)
                if c == 0:
                    ax.set_ylabel("(g) fODF" if kind == "glyph" else "(h) fixels", fontsize=FS, color=GREY, labelpad=2)
            if m != "reference":
                n = qc[m]
                gl[-1].text(0.5, -0.02, f"{n['patch_false']} / {n['patch_missed']}", transform=gl[-1].transAxes, ha="center",
                            va="top", fontsize=FS, color="#333")
        for (xa, ya), axt, corner in (((x0, y1), gl[0], (0, 1)), ((x1, y1), gl[-1], (1, 1))):
            fig.add_artist(ConnectionPatch(xyA=(xa, ya), coordsA=axo.transData, xyB=corner, coordsB=axt.transAxes, color="#8a8a8a",
                                           lw=0.7, ls=(0, (3, 2))))
        fig.text(0.5, 0.06 / Hin, "(h): grey = matched fixel, vermilion = false fixel, dashed cyan = missed second fiber; counts: false / missed in the central 7×7 patch",
                 ha="center", va="bottom", fontsize=FS, color=GREY)
        for r, lab in enumerate(["(a) b=3000", "(b) FA", "(c) |ΔFA|", "(d) |ΔMD|", "(e) V1 err."]):
            axs[r, 0].set_ylabel(lab, fontsize=FS, color=GREY, labelpad=2)
        info["figure_height_in"] = float(Hin)
    name = f"fig_maps_{S}" + os.environ.get("SUFFIX", "_maps11orig_v2")
    OUTM.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUTM / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    (OUTM / f"{name}.json").write_text(json.dumps(info, indent=1))
    print("figure height in", round(fig.get_size_inches()[1], 2)); print(info["hotspots"]["dfa"]["ik"], info["hotspots"]["dv1"]["ik"])


if __name__ == "__main__":
    main()
