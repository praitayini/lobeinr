"""v2 of fig_qual8_noLL.py (same-size layout, FILL=0): row headings and column titles black, all text TeX Gyre Heros
(loaded from figures/plots/fonts, as Fig 3), row headings at Fig 3's panel-title size (ROWFS), "INR-MSMT-CSD" on one line.
Writes only to figs_n10/out_mocks3/.

Draft mock of Fig 4 without the "LobeINR - lobe layer" column (7 columns; copy of fig_qual8.py). FILL=0 keeps the
8-column figure height (panels keep their size, gutters widen); FILL=1 lets the panels grow to fill the width (taller).
Writes only to figs_n10/out_mocks_noLL/.

Fig 4 (main text, candidate A, 8 columns): (a) |dFA| and (b) V1 error on the whole coronal slice (box = rule-selected
15x15 window, region_<S>.json; cyan arrows = fig_maps.py hotspots; numbers = WM means), (c) FURY fODF glyphs and (d) 2D fixels
of that window (white box = central 7x7). Glyphs are max-normalised per voxel (largest lobe ~0.95 voxel): shapes, not
amplitudes, are compared. Counts under (d): false fixels / missed second fibres in the 15x15 window. Usage: fig_qual8.py
"""
import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.patheffects as pe
import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "fig12"))
from style import LINE as _LINE  # noqa: E402
from style import GREY, HEAD, METHOD  # noqa: E402
from common import MP, plt, save  # noqa: E402
import style as _style  # noqa: E402
import fixel2d  # noqa: E402
BLUE = "#33a0ff"

import os as _os
import matplotlib as _mpl
FS = float(_os.environ.get('FSV', 7.2))   # every label at FS: >= 7 pt at the print width
_mpl.rcParams.update({'font.size': FS, 'xtick.labelsize': FS, 'ytick.labelsize': FS, 'legend.fontsize': FS, 'axes.titlesize': FS, 'axes.labelsize': FS})
from matplotlib import font_manager as _fm  # noqa: E402
for _f in ("texgyreheros-regular.otf", "texgyreheros-bold.otf"):   # loaded from figures/plots/fonts only, not installed
    _fm.fontManager.addfont(str(Path(__file__).resolve().parents[1] / "plots/fonts" / _f))
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["TeX Gyre Heros", "Nimbus Sans", "DejaVu Sans"], "font.size": FS,
                     "pdf.fonttype": 42, "ps.fonttype": 42, "text.hinting": "no_hinting"})
ROWFS = float(_os.environ.get("ROWFS", 8.5))   # Fig 3 panel-title size
S = "hcp_sub102816"
COLS = ["reference", "msmt_csd", "nesh", "shorepred", "inr_msmtcsd", "a2"]   # NODF not shown (appendix text only)
LAB = {"reference": "Reference", "msmt_csd": "MSMT-CSD", "nesh": "NeSH", "nodf": "NODF", "inr_msmtcsd": "INR-MSMT-CSD",
       "shorepred": "SHOREPred", "a2ll": "LobeINR\n− lobe layer", "a2": "LobeINR"}
import os
reg = json.loads((Path(os.environ["FIGS_WORK"]) / "work" / os.environ.get("REGION", f"region11_{S}.json")).read_text())
ci, j0, ck = reg["centre_ijk"]
hot = json.loads((Path(os.environ["FIGS_WORK"]) / "out" / f"fig_maps_{S}.json").read_text())["hotspots"]
import os
H = int(os.environ.get("HREG", "5"))          # region half-width for rows (c) and (d)
Z = dict(np.load(Path(os.environ["FIGS_WORK"]) / "work" / f"fx2d_{S}_{os.environ.get('ZTAG', 'r11' if H == 5 else f'typical{2 * H + 1}')}.npz"))
n = 2 * H + 1


def L(p):
    return np.asarray(nib.load(str(p)).dataobj, dtype=np.float32)


# arrow voxels (rule above), in voxel coordinates (i, k)
def vox_ik(v):
    return ci - H + v // n, ck - H + v % n


nf_inr, nf_ours = Z["inr_msmtcsd_false"].sum(1), Z["a2_false"].sum(1)
cand = [(-int(nf_inr[v]), (vox_ik(v)[0] - ci) ** 2 + (vox_ik(v)[1] - ck) ** 2, v) for v in range(n * n) if nf_inr[v] > 0 and nf_ours[v] == 0]
vA = sorted(cand)[0][2] if cand else None
cand = [((vox_ik(v)[0] - ci) ** 2 + (vox_ik(v)[1] - ck) ** 2, v) for v in range(n * n) if Z["a2_missed"][v] and not Z["inr_msmtcsd_missed"][v]]
vB = sorted(cand)[0][1] if cand else None
ARROWS = [(vox_ik(v), lab) for v, lab in ((vA, "A"), (vB, "B")) if v is not None]

mask = L(MP / "eval/work/score/common" / S / "signal_mask.nii.gz")[:, j0, :] > 0
R = MP / "eval/work/score/common" / S / "ref_dti_floor"
fa_r, v1_r = L(R / "fa.nii.gz")[:, j0, :], L(R / "v1.nii.gz")[:, j0, :, :]
wm = mask & (fa_r > 0.2)
ii, kk = np.nonzero(mask)
sl = (slice(ii.min() - 2, ii.max() + 3), slice(kk.min() - 2, kk.max() + 3))
asp = (sl[1].stop - sl[1].start) / (sl[0].stop - sl[0].start)
ERR = plt.get_cmap("magma").copy(); ERR.set_bad("#dcdcdc")
w = 6.0
FILL = os.environ.get("FILL", "0") == "1"
NREF = len(COLS) if FILL else 8                     # 8 = column count of the published figure; sets panel size and height
pw = (w - 0.3) / NREF
GAP = 0.17   # room for the number under each panel
Hin = 2 * pw * asp + 2 * pw + 3 * GAP + 0.42
WA = w * (0.995 - 0.05)
cw = WA / (NREF + (NREF - 1) * 0.04)               # panel (cell) width of the reference layout
WSP = (WA - len(COLS) * cw) / ((len(COLS) - 1) * cw)
fig = plt.figure(figsize=(w, Hin))
gs = fig.add_gridspec(4, len(COLS), height_ratios=[asp, asp, 1, 1], hspace=GAP / (pw * (2 * asp + 2) / 4), wspace=WSP, left=0.05,
                      right=0.995, top=1 - 0.36 / Hin, bottom=GAP / Hin)
from matplotlib.patches import ConnectionPatch
info = {"counts": {}}
AX = {}
for c, m in enumerate(COLS):
    if m != "reference":
        W = MP / "eval/work" / S / "sp6" / m / "dti"
        fa_m, v1_m = L(W / "fa.nii.gz")[:, j0, :], L(W / "v1.nii.gz")[:, j0, :, :]
        dfa = np.abs(fa_m - fa_r)
        cosv = np.abs((v1_m * v1_r).sum(-1)) / np.maximum(np.linalg.norm(v1_m, axis=-1) * np.linalg.norm(v1_r, axis=-1), 1e-9)
        dv1 = np.where(wm, np.degrees(np.arccos(np.clip(cosv, 0, 1))), np.nan)
    for r in range(4):
        ax = fig.add_subplot(gs[r, c]); ax.set_xticks([]); ax.set_yticks([]); AX[(r, c)] = ax
        for s_ in ax.spines.values():
            s_.set_visible(False)
        if r == 0:
            ax.set_title(LAB[m], fontsize=FS, color="black", fontweight="bold" if m == "a2" else "normal", pad=2,
                         linespacing=0.95)
        if c == 0:
            ax.set_ylabel(["(a) |ΔFA|", "(b) V1 error", "(c) fODF", "(d) fixels"][r], fontsize=ROWFS, color="black", fontweight="normal", labelpad=2)
        if r < 2:
            vmax = 0.25 if r == 0 else 45
            if m == "reference":
                cax = ax.inset_axes([0.12, 0.1, 0.1, 0.8])
                cb = fig.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(0, vmax), cmap=ERR), cax=cax,
                                  ticks=[0, vmax / 2, vmax] if r == 0 else [0, 20, 40])
                cb.ax.tick_params(labelsize=FS, length=1.5, width=0.4, pad=1); cb.outline.set_linewidth(0.3)
                if r == 1:
                    cb.ax.set_yticklabels(["0°", "20°", "40°"])
                continue
            img = dfa if r == 0 else dv1
            ax.imshow(np.where(mask, img, np.nan)[sl].T, origin="lower", interpolation="nearest", cmap=ERR, vmin=0, vmax=vmax)
            ax.add_patch(plt.Rectangle((ci - H - 0.5 - sl[0].start, ck - H - 0.5 - sl[1].start), n, n, fill=False, lw=0.8, ec=BLUE))
            hi, hk = hot["dfa" if r == 0 else "dv1"]["ik"]
            xa, ya = hi - sl[0].start, hk - sl[1].start
            ax.annotate("", xy=(xa, ya), xytext=(xa - 16, ya - 16), arrowprops=dict(arrowstyle="-|>", color="#33d6ff", lw=1.1, mutation_scale=7))
            v = np.nanmean(img[wm])
            ax.text(0.5, -0.02, f"{v:.3f}" if r == 0 else f"{v:.0f}°", transform=ax.transAxes, fontsize=FS, ha="center", va="top", color="#111")
        elif r == 3:   # fixels of the rule-window region; inner blue box = central 7x7
            nf, nm = fixel2d.draw(ax, Z, m, lw=0.7)
            pass   # no panel frame (inner 7x7 box only)
            if m != "reference":
                info["counts"][m] = [nf, nm]
                ax.text(0.5, -0.02, f"{nf} / {nm}", transform=ax.transAxes, fontsize=FS, ha="center", va="top", color="#111")
        else:          # fODF glyphs of the same region, max-normalised per voxel; same inner 7x7 box
            ax.imshow(plt.imread(Path(os.environ["FIGS_WORK"]) / "work" / f"glyphreg_{S}{os.environ.get('GTAG', '')}_{H}n_{m}.png"), extent=(ci - H - 0.5, ci + H + 0.5, ck - H - 0.5, ck + H + 0.5))
            ax.set_xlim(ci - H - 0.5, ci + H + 0.5); ax.set_ylim(ck - H - 0.5, ck + H + 0.5)
            pass   # no panel frame (inner 7x7 box only)
# zoom, drawn in the MSMT-CSD column only: (b) box -> (c) panel
cz = COLS.index("msmt_csd")
for xb, xc in ((ci - H - 0.5 - sl[0].start, 0), (ci + H + 0.5 - sl[0].start, 1)):   # (b) box = the region of (c)/(d)
    fig.add_artist(ConnectionPatch(xyA=(xb, ck - H - 0.5 - sl[1].start), coordsA=AX[(1, cz)].transData, xyB=(xc, 1), coordsB=AX[(2, cz)].transAxes,
                                   color=BLUE, lw=0.6, ls=(0, (2, 1.5))))

# key and window rule are in the paper caption
OUTM = Path(os.environ.get("OUTDIR", os.environ["FIGS_WORK"] + "/out_mocks3")); OUTM.mkdir(exist_ok=True)
name = os.environ.get("NAME", "fig_qual8_noLL_v2")
fig.savefig(OUTM / f"{name}.pdf", bbox_inches="tight")
fig.savefig(OUTM / f"{name}.png", bbox_inches="tight", dpi=150)
plt.close(fig)
info["height_in"] = Hin; info["width_in"] = w; info["fill"] = FILL
(OUTM / f"{name}.json").write_text(json.dumps(info, indent=1))
print(json.dumps(info))
