"""FiberField-style 2D fixel panels (thin direction-coloured segments, fixed length, centred in each voxel) with our encoding:
matched fixels = RGB direction lines, false fixels = vermilion at 2x width with a black outline, missed second fibres = dashed white (dark outline) along the
reference direction. Data: plots/work/fx2d_<S>_<tag>.npz (fixel2d_extract.py). Segments are the in-plane projection of a
0.8-voxel 3D segment (voxel axes; coronal slice: x = i, y = k).
"""
import os
import numpy as np
import matplotlib.patheffects as pe
from matplotlib.collections import LineCollection

VERM, CYAN = "#d55e00", "#ffffff"   # CYAN kept as the name of the missed-fibre colour: dashed white, dark outline
LW = 0.8      # pt; false fixels 2x
FALSE_EDGE = "#000000"


def false_pe(lw):
    """Black outline around a false-fixel line of width lw (pt)."""
    return [pe.Stroke(linewidth=lw + 1.0, foreground=FALSE_EDGE), pe.Normal()]


def _frame(aff):
    return aff[:3, :3] / np.linalg.norm(aff[:3, :3], axis=0)


def segments(z, m):
    Rm = _frame(z["affine"])
    c, h = z["centre"], int(z["h"])
    n = 2 * h + 1
    out = {"matched": ([], []), "false": ([], []), "missed": []}
    D, A = z[f"{m}_dirs"], z[f"{m}_afd"]
    false = np.zeros_like(A, bool) if m == "reference" else z[f"{m}_false"]
    for v in range(len(A)):
        i, k = c[0] - h + v // n, c[1] - h + v % n
        for f in np.nonzero(A[v] > 0)[0]:
            dw = D[v, f] / max(np.linalg.norm(D[v, f]), 1e-9)
            dv = dw @ Rm
            p = 0.4 * np.array([dv[0], dv[2]])
            seg, col = np.array([[i - p[0], k - p[1]], [i + p[0], k + p[1]]]), np.abs(dw)
            key = "false" if false[v, f] else "matched"
            out[key][0].append(seg); out[key][1].append(col)
        if m != "reference" and z[f"{m}_missed"][v]:
            dw = z["reference_dirs"][v, 1]; dw = dw / max(np.linalg.norm(dw), 1e-9)
            dv = dw @ Rm
            p = 0.4 * np.array([dv[0], dv[2]])
            out["missed"].append(np.array([[i - p[0], k - p[1]], [i + p[0], k + p[1]]]))
    return out


def draw(ax, z, m, fa_bg=True, flip=False, lw=LW):
    """Draw one panel in voxel coordinates (x = i, y = k). Returns (n_false, n_missed)."""
    c, h = z["centre"], int(z["h"])
    if fa_bg:
        ax.imshow(z["fa"].T, cmap="gray", vmin=0, vmax=1.6, origin="lower", interpolation="nearest",
                  extent=(c[0] - h - 0.5, c[0] + h + 0.5, c[1] - h - 0.5, c[1] + h + 0.5))
    sg = segments(z, m)
    grey = os.environ.get("FIXSTYLE") == "grey"   # matched mid-grey, missed dashed light blue
    if sg["matched"][0]:
        ax.add_collection(LineCollection(sg["matched"][0], colors="#9a9a9a" if grey else sg["matched"][1], linewidths=0.8 * lw if grey else lw,
                                         capstyle="round", zorder=3))
    if sg["false"][0]:
        ax.add_collection(LineCollection(sg["false"][0], colors=VERM, linewidths=2 * lw, capstyle="round", zorder=4,
                                         path_effects=false_pe(2 * lw)))
    if sg["missed"]:
        ax.add_collection(LineCollection(sg["missed"], colors="#56b4e9" if grey else CYAN, linewidths=0.8 * lw if grey else lw, linestyles=(0, (2, 1.5)), zorder=4,
                                         path_effects=[pe.withStroke(linewidth=lw + 0.9, foreground="#222222")]))
    lo, hi = (c[0] + h + 0.5, c[0] - h - 0.5) if flip else (c[0] - h - 0.5, c[0] + h + 0.5)
    ax.set_xlim(lo, hi); ax.set_ylim(c[1] - h - 0.5, c[1] + h + 0.5); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    return len(sg["false"][0]), len(sg["missed"])


def locator(ax, z, box_h, color="#ffd400", rect=(0.0, 0.62, 0.38, 0.38)):
    """Small whole-slice FA inset with a box on the region (box_h = half-width in voxels)."""
    import matplotlib.pyplot as plt
    fs = z["fa_slice"]
    ins = ax.inset_axes(list(rect))
    ins.imshow(fs.T, cmap="gray", vmin=0, vmax=1.0, origin="lower", interpolation="nearest")
    c = z["centre"]
    ins.add_patch(plt.Rectangle((c[0] - box_h - 0.5, c[1] - box_h - 0.5), 2 * box_h + 1, 2 * box_h + 1, fill=False, ec=color, lw=1.0))
    nz = np.nonzero(fs > 0.02)
    ins.set_xlim(nz[0].min() - 2, nz[0].max() + 2); ins.set_ylim(nz[1].min() - 2, nz[1].max() + 2)
    ins.set_xticks([]); ins.set_yticks([])
    for s in ins.spines.values():
        s.set_edgecolor("white"); s.set_linewidth(0.6)
