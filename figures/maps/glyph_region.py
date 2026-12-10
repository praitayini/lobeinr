"""FURY fODF glyphs over a (2h+1)^2 coronal region, framed like the 2D fixel row (same region, dimmed FA underlay, voxel
axes). Refit fODFs (reference: wmfod) scaled to the reference median WM l0; order 8, MRtrix3 basis = dipy 'tournier07'
(legacy=False), repulsion724, RGB by direction; one global scale (radius 0.45 voxel at the reference 90th-percentile peak).
Usage (tracto_packages): glyph_region.py <S> <i,k> <h> <m1,...>  -> plots/work/glyphreg_<S>_<h>_<m>.png
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "fig12"))
import glyphs  # noqa: F401,E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
from dipy.data import get_sphere  # noqa: E402
from dipy.reconst.shm import real_sh_tournier  # noqa: E402
from fury import actor, window  # noqa: E402

MP = Path(os.environ["MP"])
ROOT = MP.parent
S, c, h, meths = sys.argv[1], [int(x) for x in sys.argv[2].split(",")], int(sys.argv[3]), sys.argv[4].split(",")
j0, n = 87, 2 * int(sys.argv[3]) + 1
R = ROOT / "data_v14" / S / "ref"
wimg = nib.load(str(R / "wm_mask_fa02.nii.gz")); wm, aff = wimg.get_fdata() > 0, wimg.affine
fa = np.nan_to_num(nib.load(str(R / "dti/fa.nii.gz")).get_fdata()).astype(np.float32)
I, K = slice(c[0] - h, c[0] + h + 1), slice(c[1] - h, c[1] + h + 1)
Rm = aff[:3, :3] / np.linalg.norm(aff[:3, :3], axis=0)
sphere = get_sphere(name="repulsion724").subdivide(n=1) if __import__("os").environ.get("NORM") == "1" else get_sphere(name="repulsion724")   # smoother surface
ww = sphere.vertices @ Rm.T; ww /= np.linalg.norm(ww, axis=1, keepdims=True)
B, _, _ = real_sh_tournier(8, np.arccos(np.clip(ww[:, 2], -1, 1)), np.arctan2(ww[:, 1], ww[:, 0]), legacy=False)
ref_med, scale = None, None
for m in ["reference"] + meths:
    f = R / "fod/wmfod.nii.gz" if m == "reference" else MP / "eval/work" / S / "sp6" / m / "refit_brain/fod.nii.gz"
    img = nib.load(str(f))
    l0 = np.asarray(img.dataobj[..., 0], np.float32)
    med = float(np.median(l0[wm]))
    ref_med = med if m == "reference" else ref_med
    sh = np.asarray(img.dataobj[I, j0, K, :45], np.float32) * (ref_med / med)        # (n, n, 45)
    sf = np.clip(sh @ B.T, 0, None)[:, None]                                          # (n, 1, n, nv)
    G = float(__import__("os").environ.get("GAMMA", "1"))
    if G != 1:   # display only: sf**G (G < 1) widens the lobes; peak directions unchanged
        sf = sf ** G
    if m == "reference":
        wmr = wm[I, j0, K]
        scale = float(__import__('os').environ.get('GLYPH_R', '0.45')) / np.percentile(sf[:, 0][wmr].max(-1), 90)
    sc = window.Scene(); sc.background((1, 1, 1))
    u = actor.slicer(fa[I, j0, K][:, None, :], affine=np.eye(4), value_range=(0, 1.6), interpolation="nearest")
    u.display_extent(0, n - 1, 0, 0, 0, n - 1); u.SetPosition(0, 0.6, 0); sc.add(u)
    if __import__("os").environ.get("NORM") == "1":   # per-voxel max-normalised: largest lobe ~0.95 voxel long
        oa = actor.odf_slicer(sf, sphere=sphere, scale=0.475, norm=True, colormap=None)
    else:
        oa = actor.odf_slicer(sf, sphere=sphere, scale=scale, norm=False, colormap=None)
    oa.display_extent(0, n - 1, 0, 0, 0, n - 1); sc.add(oa)
    cc = (n - 1) / 2
    sc.set_camera(position=(cc, -80, cc), focal_point=(cc, 0, cc), view_up=(0, 0, 1)); sc.projection("parallel")
    sc.GetActiveCamera().SetParallelScale(n / 2)
    window.record(scene=sc, out_path=str(Path(os.environ["FIGS_WORK"]) / "work" / f"glyphreg_{S}{__import__('os').environ.get('GTAG', '')}_{h}{'n' if __import__('os').environ.get('NORM') == '1' else ''}_{m}.png"), size=(int(__import__('os').environ.get('PX', '1600')),) * 2, reset_camera=False)
    print("glyphs", h, m, flush=True)
