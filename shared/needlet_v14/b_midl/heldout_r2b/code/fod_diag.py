"""Step 1 fODF diagnostics on the TRACKED fODFs (scaled refit_brain, tournier07 lmax 8; reference = ref/fod/wmfod).
Per voxel: l0, SH band power, peaks (1026-pt sphere local maxima, refined), main-peak half-max width, lobes above the
iFOD2 cutoff 0.1, spurious lobes (amp > 0.1, > 25 deg from every reference lobe > 0.1), main-peak error vs nearest
reference lobe, neighbour coherence (angle from main peak to the closest lobe > 0.1 of the voxel 1 step along it).
Regions: WMcore (ref FA>0.2 eroded 1), WMedge, OUT2 (within 2 vox outside WM), OUTfar (rest of brain); x crossing
(reference >= 2 lobes > 0.1 separated > 30 deg). Usage: fod_diag.py S -> out/diag/S/{summary.json, vox_<m>.npz}"""
import json
import os
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from dipy.core.subdivide_octahedron import create_unit_sphere
from dipy.reconst.shm import real_sh_tournier
from scipy.ndimage import binary_dilation, binary_erosion
from scipy.spatial import ConvexHull

ROOT = Path(os.environ["ANGULAR_SR"])
B = ROOT / "experiments/needlet_v14/b_midl"
S = sys.argv[1]
R = ROOT / "data_v14" / S / "ref"
O = B / "heldout_r2b/out/diag" / S
O.mkdir(parents=True, exist_ok=True)
SRC = {"reference": R / "fod/wmfod.nii.gz"}
for m in sys.argv[2].split(",") if len(sys.argv) > 2 else ["A", "inr_msmtcsd", "msmt_csd", "D"]:
    p = B / "tracto_fix/work" / S / f"fod_{m}.nii"
    SRC[m] = p if p.exists() else B / "track_why/work" / S / f"fod_{m}.nii"
CUT = 0.1
K = 4


def Ymat(v):
    th = np.arccos(np.clip(v[:, 2], -1, 1))
    ph = np.arctan2(v[:, 1], v[:, 0])
    return real_sh_tournier(8, th, ph, legacy=False)[0].astype(np.float32)


sph = create_unit_sphere(recursion_level=6)
V = sph.vertices.astype(np.float64)
hemi = (V[:, 2] > 1e-9) | ((np.abs(V[:, 2]) <= 1e-9) & ((V[:, 1] > 1e-9) | ((np.abs(V[:, 1]) <= 1e-9) & (V[:, 0] > 0))))
hull = ConvexHull(V)
nb = [set() for _ in range(len(V))]
for t in hull.simplices:
    for i in t:
        nb[i].update(t)
maxn = max(len(s) for s in nb) - 1
NB = np.array([sorted(s - {i}) + [i] * (maxn - len(s - {i})) for i, s in enumerate(nb)])
YV = Ymat(V)
# local refinement grids (tangent-plane offsets)
g = np.linspace(-1, 1, 7)
OFF = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
# ring template for width: angles 2..60 deg, 12 azimuths
TH = np.deg2rad(np.arange(2, 62, 2))
AZ = np.linspace(0, 2 * np.pi, 12, endpoint=False)


def frame(u):
    a = np.where(np.abs(u[:, :1]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))
    e1 = np.cross(u, a)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    return e1, np.cross(u, e1)


def refine(c, u):
    for step in (np.deg2rad(3.5), np.deg2rad(1.0), np.deg2rad(0.3)):
        e1, e2 = frame(u)
        cand = u[:, None] + step * (OFF[None, :, :1] * e1[:, None] + OFF[None, :, 1:] * e2[:, None])
        cand /= np.linalg.norm(cand, axis=2, keepdims=True)
        amp = np.einsum("nc,npc->np", c, Ymat(cand.reshape(-1, 3)).reshape(len(u), len(OFF), 45))
        u = cand[np.arange(len(u)), amp.argmax(1)]
    amp = np.einsum("nc,nc->n", c, Ymat(u))
    return u, amp


def analyse(C):
    """C (n, 45) -> dict of per-voxel arrays (peaks = local maxima on a 4098-pt sphere, ~3.2 deg spacing, no refinement)."""
    n = len(C)
    out = {"l0": C[:, 0].copy()}
    for l, (lo, hi) in enumerate([(0, 1), (1, 6), (6, 15), (15, 28), (28, 45)]):
        out[f"P{2 * l}"] = (C[:, lo:hi] ** 2).sum(1)
    D = np.full((n, K, 3), np.nan, np.float32)
    Am = np.zeros((n, K), np.float32)
    Wd = np.full(n, np.nan, np.float32)
    mn = np.zeros(n, np.float32)
    ch = 8000
    for s in range(0, n, ch):
        c = C[s:s + ch]
        sf = c @ YV.T
        mn[s:s + ch] = sf.min(1)
        ismax = np.ones(sf.shape, bool)
        for j in range(NB.shape[1]):
            ismax &= sf >= sf[:, NB[:, j]]
        ismax &= (sf > 0) & hemi[None]
        sfm = np.where(ismax, sf, -np.inf)
        top = np.argpartition(-sfm, K, 1)[:, :K]
        tv = np.take_along_axis(sfm, top, 1)
        o = np.argsort(-tv, 1)
        top, tv = np.take_along_axis(top, o, 1), np.take_along_axis(tv, o, 1)
        ok = tv > 0
        D[s:s + ch] = np.where(ok[..., None], V[top], np.nan)
        Am[s:s + ch] = np.where(ok, tv, 0)
        # main-peak width: solid angle of {SF > 0.5 peak1} within 40 deg of the main peak -> equivalent cone half-angle
        u = V[top[:, 0]]
        cs = np.abs(u @ V.T) > np.cos(np.deg2rad(40))
        frac = ((sf > 0.5 * tv[:, :1]) & cs).sum(1) / len(V)  # both antipodal caps: frac = 1 - cos(theta)
        Wd[s:s + ch] = np.where(ok[:, 0], np.rad2deg(np.arccos(np.clip(1 - frac, -1, 1))), np.nan)
    out.update(dirs=D, amps=Am, width=Wd, sfmin=mn)
    return out


def ang(a, b):
    return np.rad2deg(np.arccos(np.clip(np.abs(np.einsum("...c,...c->...", a, b)), 0, 1)))


wm = np.asarray(nib.load(str(R / "wm_mask_fa02.nii.gz")).dataobj) > 0
br = np.asarray(nib.load(str(R / "mask_input_std.nii.gz")).dataobj) > 0
core = binary_erosion(wm)
d2 = binary_dilation(wm, iterations=2)
reg = np.zeros(wm.shape, np.int8)
reg[br & ~d2] = 4
reg[br & d2 & ~wm] = 3
reg[wm & ~core] = 2
reg[core] = 1
RN = {1: "WMcore", 2: "WMedge", 3: "OUT2", 4: "OUTfar"}
vox = np.flatnonzero(br.ravel())
ijk = np.stack(np.unravel_index(vox, br.shape), 1)
lut = -np.ones(br.size, np.int64)
lut[vox] = np.arange(len(vox))
img = nib.load(str(R / "wm_mask_fa02.nii.gz"))
# neighbour along the main direction: voxel axes (affine) -> step in voxel index space
Ainv = np.linalg.inv(img.affine[:3, :3] / np.abs(np.diag(img.affine[:3, :3]))[None])
res = {}
for m, p in SRC.items():
    f = O / f"vox_{m}.npz"
    if f.exists():
        res[m] = dict(np.load(f))
        continue
    a = np.asarray(nib.load(str(p)).dataobj, np.float32).reshape(-1, 45)[vox]
    r = analyse(np.nan_to_num(a))
    np.savez_compressed(f, **r)
    res[m] = r
    print(m, "analysed", flush=True)
ref = res["reference"]
rl = (ref["amps"] > CUT)
cross = rl[:, 1] & (ang(ref["dirs"][:, 0], ref["dirs"][:, 1]) > 30)
rv = reg.ravel()[vox]
summ = {}
for m, r in res.items():
    lob = r["amps"] > CUT
    nl = lob.sum(1)
    # spurious = lobe > cut farther than 25 deg from every reference lobe > cut
    dmin = np.full(r["amps"].shape, 90.0)
    for j in range(K):
        aj = np.where(rl[:, j][:, None], ang(np.nan_to_num(r["dirs"]), np.nan_to_num(ref["dirs"][:, j])[:, None]), 90.0)
        dmin = np.minimum(dmin, aj)
    spur = lob & (dmin > 25)
    spamp = np.where(spur, r["amps"], 0).sum(1)
    err1 = np.where(lob[:, 0] & rl.any(1), dmin[:, 0], np.nan)
    # neighbour coherence
    u = np.nan_to_num(r["dirs"][:, 0])
    st = np.rint(u @ Ainv.T).astype(int)
    nbv = ijk + st
    okn = (np.abs(st).sum(1) > 0) & (nbv >= 0).all(1) & (nbv < np.array(br.shape)).all(1)
    nbi = np.where(okn, lut[np.ravel_multi_index(np.clip(nbv, 0, np.array(br.shape) - 1).T, br.shape)], -1)
    okn &= (nbi >= 0) & lob[:, 0]
    nd = r["dirs"][np.maximum(nbi, 0)]
    nlob = lob[np.maximum(nbi, 0)]
    coh = np.where(nlob, ang(np.nan_to_num(nd), u[:, None]), 90.0).min(1)
    coh = np.where(okn & nlob.any(1), coh, np.nan)
    coh_main = np.where(okn, ang(np.nan_to_num(nd[:, 0]), u), np.nan)
    np.savez_compressed(O / f"derived_{m}.npz", nl=nl, spur=spur.sum(1), spamp=spamp, err1=err1, coh=coh, coh_main=coh_main)
    tot = sum(r[f"P{l}"] for l in (0, 2, 4, 6, 8))
    sm = {}
    for rid, rn in list(RN.items()) + [(0, "WMcross"), (-1, "WM")]:
        sel = (rv == rid) if rid > 0 else ((rv <= 2) & (rv >= 1) & cross if rid == 0 else (rv <= 2) & (rv >= 1))
        d = {"n": int(sel.sum())}
        d["l0_med"] = float(np.median(r["l0"][sel]))
        d["peak1_med"] = float(np.median(r["amps"][sel, 0]))
        d["peak1_over_l0"] = float(np.median(r["amps"][sel, 0] / np.maximum(r["l0"][sel], 1e-6)))
        d["width_med"] = float(np.nanmedian(r["width"][sel]))
        for l in (2, 4, 6, 8):
            d[f"Pfrac{l}"] = float(np.mean(r[f"P{l}"][sel]) / np.mean(tot[sel]))
        d["P8_over_P2"] = float(np.mean(r["P8"][sel]) / np.mean(r["P2"][sel]))
        d["n_lobes_mean"] = float(nl[sel].mean())
        d["frac_ge2_lobes"] = float((nl[sel] >= 2).mean())
        d["frac_ge3_lobes"] = float((nl[sel] >= 3).mean())
        d["frac_any_lobe"] = float((nl[sel] >= 1).mean())
        d["spur_per_vox"] = float(spur.sum(1)[sel].mean())
        d["frac_vox_spur"] = float((spur.sum(1)[sel] > 0).mean())
        d["spur_amp_mean"] = float(spamp[sel].mean())
        d["spur_amp_rel_peak1"] = float(np.mean(spamp[sel] / np.maximum(r["amps"][sel, 0], 1e-6)))
        mid = lob[sel, 1:] & (r["amps"][sel, 1:] < 0.3 * r["amps"][sel, :1])
        d["minor_lobes_lt30pct_per_vox"] = float(mid.sum(1).mean())
        d["sfmin_med"] = float(np.median(r["sfmin"][sel]))
        d["err1_med"] = float(np.nanmedian(err1[sel]))
        d["err1_gt20"] = float(np.nanmean(err1[sel] > 20))
        d["coh_med"] = float(np.nanmedian(coh[sel]))
        d["coh_gt20"] = float(np.nanmean(coh[sel] > 20))
        d["cohmain_med"] = float(np.nanmedian(coh_main[sel]))
        sm[rn] = d
    summ[m] = sm
(O / "summary.json").write_text(json.dumps(summ, indent=1))
keys = list(next(iter(summ.values()))["WM"].keys())
for rn in ["WMcore", "WMedge", "WMcross", "OUT2", "OUTfar"]:
    print(f"\n## {rn}")
    print("| metric | " + " | ".join(summ) + " |")
    for k in keys:
        print(f"| {k} | " + " | ".join(f"{summ[m][rn][k]:.4g}" for m in summ) + " |")
