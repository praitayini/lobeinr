"""v2 of fig_maps_merged_bottom.py: headings black (map title and zoom-block titles at ROWFS, regular), method labels black,
all text TeX Gyre Heros; zoom-block title defaults to "Fig. 4 window" (the paper's). Writes only to figs_n10/out_mocks3/.

Bottom block of the merged appendix maps figure: whole-slice LobeINR minus INR-MSMT-CSD false fixels per WM voxel with
two zoom blocks: Typical = the 11x11 rule window of Fig 4 (plots/work/region11_<S>.json) and Worst for LobeINR = the 7x7
sub-patch with the largest LobeINR - INR difference inside the 15x15 window (>= 30 reference crossings) with the highest
LobeINR - INR false fixels per WM voxel (plots/work/region_<S>.json "worst"). Zooms: glyphs over 1 - ACC per voxel, false
fixels vermilion (2x, black outline), missed second fibres dashed white with a dark outline. -> out/fig_maps_merged_bottom.{png,pdf}"""
import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.patheffects as pe
import nibabel as nib
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import ConnectionPatch

sys.path.insert(0, str(Path(__file__).resolve().parent / "fig12"))
from style import LINE as _LINE  # noqa: E402
from style import GREY, HEAD  # noqa: E402
from common import MP, plt, save  # noqa: E402
import style as _style  # noqa: E402
import fixel2d  # noqa: E402

import os
import os as _os
import matplotlib as _mpl
FS = float(_os.environ.get('FSV', 7.4))   # every label at FS: >= 7 pt at the print width
_mpl.rcParams.update({'font.size': FS, 'xtick.labelsize': FS, 'ytick.labelsize': FS, 'legend.fontsize': FS, 'axes.titlesize': FS, 'axes.labelsize': FS})
from matplotlib import font_manager as _fm  # noqa: E402
for _f in ("texgyreheros-regular.otf", "texgyreheros-bold.otf"):   # loaded from figures/plots/fonts only, not installed
    _fm.fontManager.addfont(str(Path(__file__).resolve().parents[1] / "plots/fonts" / _f))
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["TeX Gyre Heros", "Nimbus Sans", "DejaVu Sans"],
                     "pdf.fonttype": 42, "ps.fonttype": 42, "text.hinting": "no_hinting", "font.size": FS})
ROWFS = float(os.environ.get("ROWFS", 8.5))   # row / panel headings at the Fig 3 panel-title size
OUTM = Path(os.environ["FIGS_WORK"]) / "out_mocks3"

S = "hcp_sub102816"
ZM = ["reference", "inr_msmtcsd", "a2ll", "a2"]
SH = {"reference": "Ref.", "inr_msmtcsd": "INR-MSMT-CSD", "a2ll": "− lobe layer", "a2": "LobeINR"}
W = Path(os.environ["FIGS_WORK"]) / "work"
reg = json.loads((W / f"region_{S}.json").read_text())
import os
r11 = json.loads((W / os.environ.get("REGION", f"region11_{S}.json")).read_text())
ci, j0, ck = r11["centre_ijk"]
wp = reg["worst"]["patch_centre_ijk"]
REG = {"typical": dict(c=(ci, ck), h=5, npz=f"qual_{S}" + os.environ.get("QSFX", "_typical11"), glyph=os.environ.get("QSFX", "_typical11")[1:], fx=f"fx2d_{S}_" + os.environ.get("ZTAG", "r11"), col="#33a0ff", title=os.environ.get("TTITLE", "Fig. 4 window")),
       "worst": dict(c=(wp[0], wp[2]), h=3, npz=f"qual_{S}_worst", glyph="worst", fx=f"fx2d_{S}_worst7", col="#ff6a00", title="Worst (for LobeINR)")}
fd = np.load(W / f"falsediff_{S}.npz")


def L(p):
    return np.asarray(nib.load(str(p)).dataobj, dtype=np.float32)


mask = L(MP / "eval/work/score/common" / S / "signal_mask.nii.gz")[:, j0, :] > 0
fa_r = L(MP / "eval/work/score/common" / S / "ref_dti_floor" / "fa.nii.gz")[:, j0, :]
wm = mask & (fa_r > 0.2)
ii, kk = np.nonzero(mask)
sl = (slice(ii.min() - 2, ii.max() + 3), slice(kk.min() - 2, kk.max() + 3))
ERR = plt.get_cmap("magma").copy(); ERR.set_bad("#dcdcdc")
DIV = plt.get_cmap("RdBu_r").copy(); DIV.set_bad("#e6e6e6")
w, ZH = 6.0, 2.05
H = ZH + 0.92
fig = plt.figure(figsize=(w, H))
yb1 = 1 - 0.48 / H
yb0 = yb1 - ZH / H
bot = fig.add_gridspec(1, 3, width_ratios=[1, 1.15, 1], wspace=0.12, left=0.05, right=0.995, top=yb1, bottom=yb0)
axm = fig.add_subplot(bot[0, 1])
axm.imshow(np.where(wm, fd["diff"], np.nan)[sl].T, origin="lower", interpolation="nearest", cmap=DIV, vmin=-2, vmax=2)
axm.set_xticks([]); axm.set_yticks([])
for s_ in axm.spines.values():
    s_.set_visible(False)
axm.set_title("LobeINR − INR-MSMT-CSD\nfalse fixels per WM voxel", fontsize=ROWFS, color="black", pad=2)
cax = axm.inset_axes([0.15, -0.07, 0.7, 0.04])
cb = fig.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(-2, 2), cmap=DIV), cax=cax, orientation="horizontal", ticks=[-2, 0, 2])
cb.ax.tick_params(labelsize=FS, length=1.5, pad=1); cb.outline.set_linewidth(0.3)
cb.ax.set_xticklabels(["−2 (LobeINR fewer)", "0", "+2"])
info = {}
for side, tag in ((0, "typical"), (2, "worst")):
    R = REG[tag]; (pi, pk), h, col = R["c"], R["h"], R["col"]; n = 2 * h + 1
    axm.add_patch(plt.Rectangle((pi - h - 0.5 - sl[0].start, pk - h - 0.5 - sl[1].start), n, n, fill=False, lw=1.0, ec=col, ls=(0, (3, 1.5))))
    z = dict(np.load(W / f"{R['npz']}.npz")); cnt = json.loads((W / f"{R['npz']}.json").read_text())["counts"]
    zz = dict(np.load(W / f"{R['fx']}.npz"))
    off = np.array([zz["centre"][0] - h, zz["centre"][1] - h])
    g2 = bot[0, side].subgridspec(2, 2, wspace=0.05, hspace=0.36)
    axs = []
    for q, m in enumerate(ZM):
        ax = fig.add_subplot(g2[q // 2, q % 2]); axs.append(ax)
        ext = (-0.5, n - 0.5, -0.5, n - 0.5)
        if m == "reference":
            one = np.full((n, n), np.nan)
        else:
            a_, b_ = z["reference_sh"], z[f"{m}_sh"]
            one = (1 - (a_ * b_).sum(1) / np.maximum(np.linalg.norm(a_, axis=1) * np.linalg.norm(b_, axis=1), 1e-9)).reshape(n, n)
        ax.imshow(one.T, origin="lower", cmap=ERR, vmin=0, vmax=0.6, extent=ext)
        if m == "reference":
            ax.set_facecolor("#f2f2f2")
        ov = plt.imread(W / f"siinr_{S}_{R['glyph']}_{m}.png")[..., :3]
        ax.imshow(np.dstack([ov, (ov.min(-1) < 0.97).astype(float)]), extent=ext)
        if m != "reference":
            sg = fixel2d.segments(zz, m)
            if sg["false"][0]:
                lwf = 1.6 if n > 7 else 2.0
                ax.add_collection(LineCollection([s - off for s in sg["false"][0]], colors=fixel2d.VERM, linewidths=lwf, zorder=5,
                                                 path_effects=fixel2d.false_pe(lwf)))
            if sg["missed"]:
                ax.add_collection(LineCollection([s - off for s in sg["missed"]], colors=fixel2d.CYAN, linewidths=0.8 if n > 7 else 1.0,
                                                 linestyles=(0, (2, 1.2)), zorder=5, path_effects=[pe.withStroke(linewidth=1.6 if n > 7 else 1.9, foreground="#222222")]))
        ax.set_xlim(-0.5, n - 0.5); ax.set_ylim(-0.5, n - 0.5); ax.set_xticks([]); ax.set_yticks([])
        for s_ in ax.spines.values():
            s_.set_edgecolor(col); s_.set_linewidth(0.8); s_.set_linestyle((0, (3, 1.5)))
        lab = SH[m] if m == "reference" else f"{SH[m]}\n{cnt[m]['patch_false']} / {cnt[m]['patch_missed']}"
        ax.set_title(lab, fontsize=FS, color="black", pad=1.5, linespacing=1.0)
        info.setdefault(tag, {})[m] = cnt.get(m, {})
    axs[0].text(0.0, 1.36, R["title"], transform=axs[0].transAxes, fontsize=ROWFS, color="black", va="bottom")
    xa = pi - sl[0].start + (-(h + 0.5) if side == 0 else h + 0.5)
    for corner_y, ax_t, cy in ((pk - sl[1].start + h + 0.5, axs[1 if side == 0 else 0], 1), (pk - sl[1].start - h - 0.5, axs[3 if side == 0 else 2], 0)):
        fig.add_artist(ConnectionPatch(xyA=(xa, corner_y), coordsA=axm.transData, xyB=(1 if side == 0 else 0, cy), coordsB=ax_t.transAxes,
                                       color=col, lw=0.7, ls=(0, (3, 2))))
cax2 = fig.add_axes([0.06, yb0 - 0.32 / H, 0.25, 0.012 * 4.97 / H])
cb2 = fig.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(0, 0.6), cmap=ERR), cax=cax2, orientation="horizontal", ticks=[0, 0.3, 0.6])
cb2.ax.tick_params(labelsize=FS, length=1.5, pad=1); cb2.outline.set_linewidth(0.3)
cb2.set_label("1 − ACC per voxel", fontsize=FS, labelpad=1)
name = "fig_maps_merged_bottom" + os.environ.get("SUFFIX", "_v2")
OUTM.mkdir(exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(OUTM / f"{name}.{ext}", bbox_inches="tight")
plt.close(fig)
print("height", H, json.dumps(info))
