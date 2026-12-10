"""Overlay renders for the SIINR-style Fig 4 candidate (tracto_packages, headless Mesa EGL): per region tag and method, FURY
odf_slicer glyphs of the 7x7 patch (same sphere / basis / scale rule as qual_render.py) plus fixel overlays: false fixels
vermilion (2x width), missed second reference fibres dashed cyan; matched fixels not drawn. White background (made
transparent when composited over the 1 - ACC map). Usage: qual_render2.py <S> <tag: typical|worst> <m1,...>
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "fig12"))
import glyphs  # noqa: F401,E402
import numpy as np  # noqa: E402
from dipy.data import get_sphere  # noqa: E402
from dipy.reconst.shm import real_sh_tournier  # noqa: E402
from fury import actor, window  # noqa: E402

MP = Path(os.environ["MP"])
S, tag, meths = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
z = dict(np.load(Path(os.environ["FIGS_WORK"]) / "work" / (f"qual_{S}.npz" if tag == "typical" else f"qual_{S}_{tag}.npz")))
aff = z["affine"]
Rm = aff[:3, :3] / np.linalg.norm(aff[:3, :3], axis=0)
VERM, CYAN = (0xd5 / 255, 0x5e / 255, 0.0), (0.0, 0.85, 1.0)
PX, LW = 1000, 13
import os
NOFIX = os.environ.get("NOFIX") == "1"   # glyphs only (fixels drawn in 2D by fig_siinr.py)
sphere = get_sphere(name="repulsion724")
ww = sphere.vertices @ Rm.T; ww /= np.linalg.norm(ww, axis=1, keepdims=True)
B, _, _ = real_sh_tournier(8, np.arccos(np.clip(ww[:, 2], -1, 1)), np.arctan2(ww[:, 1], ww[:, 0]), legacy=False)
ref_sf = np.clip(z["reference_sh"] @ B.T, 0, None)
scale = 0.5 / np.percentile(ref_sf.max(1)[z["wm_patch"]], 90)
n = 15
inp = np.array([abs(v // n - 7) <= 3 and abs(v % n - 7) <= 3 for v in range(n * n)])


def to_vox(d):
    return d @ Rm


for m in ["reference"] + meths:
    sc = window.Scene(); sc.background((1, 1, 1))
    sf = np.clip(z[f"{m}_sh"] @ B.T, 0, None).reshape(7, 7, -1)[:, None]
    oa = actor.odf_slicer(sf, sphere=sphere, scale=scale, norm=False, colormap=None)
    oa.display_extent(0, 6, 0, 0, 0, 6); sc.add(oa)
    if m != "reference" and not NOFIX:
        D, A, false, miss, rdir = z[f"{m}_dirs"][inp], z[f"{m}_afd"][inp], z[f"{m}_false"][inp], z[f"{m}_missed"][inp], z["reference_dirs"][inp]
        Dv = to_vox(D.reshape(-1, 3)).reshape(D.shape)
        sel = (A > 0) & false
        if sel.any():
            pk = np.where(sel[..., None], Dv, 0).reshape(7, 1, 7, D.shape[1], 3)
            pv = np.where(sel, 0.45, 0).reshape(7, 1, 7, D.shape[1])
            pa = actor.peak_slicer(pk, peaks_values=pv, colors=VERM, linewidth=2 * LW)
            pa.display_extent(0, 6, 0, 0, 0, 6); pa.SetPosition(0, -0.6, 0); sc.add(pa)
        segs = []
        for v in np.nonzero(miss)[0]:
            i, k = divmod(v, 7)
            d = to_vox(rdir[v, 1]); d /= np.linalg.norm(d)
            c = np.array([i, -0.7, k], float)
            for t0 in np.linspace(-0.42, 0.30, 4):
                segs.append(np.stack([c + t0 * d, c + (t0 + 0.12) * d]))
        if segs:
            sc.add(actor.line(segs, colors=CYAN, linewidth=LW))
    sc.set_camera(position=(3, -60, 3), focal_point=(3, 0, 3), view_up=(0, 0, 1)); sc.projection("parallel")
    sc.GetActiveCamera().SetParallelScale(3.5 + 0.02)
    window.record(scene=sc, out_path=str(Path(os.environ["FIGS_WORK"]) / "work" / f"siinr_{S}_{tag}_{m}.png"), size=(PX, PX), reset_camera=False)
    print(tag, m)
