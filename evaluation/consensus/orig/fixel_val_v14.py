"""Fixel-level validation against the independent reference (MRtrix fod2fixel of ref/fod/wmfod.nii.gz).

Reference fixels: fod2fixel (default FMLS thresholds) of the reference MSMT-CSD WM fODF inside the reference WM mask
(FA > 0.2), with -afd, -peak_amp, -disp. Methods:
  student  fiberfield_ts-style dir: peaks.nii.gz (MAP-K lobes after the own-peak rule, w_k u_k, scanner frame) and
           lobes.nii.gz (w, kappa of the MAP-K lobes, sorted by w; kappa of the dominant lobe used for dispersion)
  fod      any MRtrix tournier07 fODF (scanner frame) -> fod2fixel with the same defaults
Metrics in WM and in reference-crossing voxels (>= 2 reference fixels):
  count confusion (reference 1 / 2 / 3+ x method 0 / 1 / 2 / 3+), exact-count agreement
  matched fixels (greedy, <= 25 deg, sign-invariant): mean / median angular error, fraction of ref fixels matched
  fraction vs AFD on matched pairs: within-voxel fractions (method w_k / sum w or afd_k / sum afd vs ref afd_k / sum afd):
    Pearson r and RMSE; raw values (method w or afd vs ref afd): Pearson r
  dispersion of the dominant matched fixel: Spearman rho of method dispersion (fod2fixel disp; student 1 / kappa) vs ref
    fod2fixel disp
Usage: fixel_val_v14.py --subject S --tag T --work DIR [--student NAME=DIR] [--fod NAME=PATH ...] --out JSON
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.stats import pearsonr, spearmanr

ROOT = Path(os.environ["ANGULAR_SR"])
ENV = dict(os.environ, PATH=os.environ["MRTRIX_BIN"] + ":" + os.environ.get("PATH", ""))
MATCH = 25.0
MAXF = 32   # pad width; every fixel of a voxel is kept (asserted in fixels()), so counts use the full set


def sh(cmd):
    subprocess.run([str(c) for c in cmd], check=True, env=ENV)


def fixels(fod: Path, mask: Path, out: Path) -> dict:
    """fod2fixel -> padded per-voxel arrays (flat voxel index order of the mask): dirs (V, MAXF, 3), afd, disp, count."""
    stamp = out / ".src"
    src = f"{Path(fod).resolve()} {os.path.getmtime(fod):.6f}"
    if (out / "index.mif").exists() and (not stamp.exists() or stamp.read_text() != src):
        import shutil
        shutil.rmtree(out)                      # cache built from another (older) fODF: rebuild
    if not (out / "index.mif").exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        sh(["fod2fixel", fod, out, "-mask", mask, "-afd", "afd.mif", "-peak_amp", "peak_amp.mif", "-disp", "disp.mif",
            "-quiet", "-nthreads", "8"])
    if not (out / ".strides_ok").exists():
        # fixel data files carry stride -1 on the fixel axis; NIfTI export would store that axis reversed (fixel i ->
        # N-1-i in nibabel), so force positive strides for the data files (the spatial index image keeps its affine)
        sh(["mrconvert", out / "index.mif", out / "index.nii", "-quiet", "-force"])
        for f in ("directions", "afd", "peak_amp", "disp"):
            sh(["mrconvert", out / f"{f}.mif", out / f"{f}.nii", "-strides", "1,2,3", "-quiet", "-force"])
        (out / ".strides_ok").write_text("1")
        stamp.write_text(src)
    m = nib.load(str(mask)).get_fdata() > 0
    idx = np.asarray(nib.load(str(out / "index.nii")).dataobj)[m]                       # (V, 2): count, offset
    d = np.asarray(nib.load(str(out / "directions.nii")).dataobj, np.float32).reshape(-1, 3)
    afd = np.asarray(nib.load(str(out / "afd.nii")).dataobj, np.float32).reshape(-1)
    disp = np.asarray(nib.load(str(out / "disp.nii")).dataobj, np.float32).reshape(-1)
    V = idx.shape[0]
    D = np.zeros((V, MAXF, 3), np.float32)
    A = np.zeros((V, MAXF), np.float32)
    S = np.zeros((V, MAXF), np.float32)
    cnt = idx[:, 0].astype(int)
    assert cnt.max(initial=0) <= MAXF, f"{out}: {cnt.max()} fixels in a voxel > MAXF={MAXF}"
    for j in range(MAXF):
        sel = cnt > j
        o = idx[sel, 1].astype(int) + j
        D[sel, j], A[sel, j], S[sel, j] = d[o], afd[o], disp[o]
    # sort by afd (descending)
    order = np.argsort(-A, 1)
    return {"dirs": np.take_along_axis(D, order[..., None], 1), "afd": np.take_along_axis(A, order, 1),
            "disp": np.take_along_axis(S, order, 1), "count": cnt}


def student(d: Path, mask: Path) -> dict:
    m = nib.load(str(mask)).get_fdata() > 0
    pk = np.nan_to_num(np.asarray(nib.load(str(d / "peaks.nii.gz")).dataobj, np.float32)[m]).reshape(-1, 3, 3)
    w = np.linalg.norm(pk, axis=-1)
    u = pk / np.maximum(w, 1e-12)[..., None]
    order = np.argsort(-w, 1)
    w = np.take_along_axis(w, order, 1)
    u = np.take_along_axis(u, order[..., None], 1)
    lob = np.asarray(nib.load(str(d / "lobes.nii.gz")).dataobj, np.float32)[m].reshape(-1, 3, 2)
    V = w.shape[0]
    D = np.zeros((V, MAXF, 3), np.float32)
    A = np.zeros((V, MAXF), np.float32)
    S = np.zeros((V, MAXF), np.float32)
    D[:, :3], A[:, :3] = u, w
    S[:, 0] = 1.0 / np.maximum(lob[:, 0, 1], 1e-6)
    return {"dirs": D, "afd": A, "disp": S, "count": (w > 0).sum(1)}


def match(rd, rv, md, mv):
    """Greedy sign-invariant matching <= MATCH deg. Returns (V, MAXF) index of matched method fixel or -1, angles."""
    V, W = rd.shape[0], rd.shape[1]
    # fixels are sorted by afd (valid ones first), so only the first K columns can hold fixels: match on those
    K = max(1, int(max(rv.sum(1).max(initial=0), mv.sum(1).max(initial=0))))
    mi_full = np.full((V, W), -1)
    ma_full = np.full((V, W), np.nan)
    rd, rv, md, mv = rd[:, :K], rv[:, :K], md[:, :K], mv[:, :K]
    cos = np.abs(np.einsum("vik,vjk->vij", rd, md)).clip(0, 1)
    ang = np.where(rv[:, :, None] & mv[:, None, :], np.degrees(np.arccos(cos)), np.inf)
    mi = np.full((V, K), -1)
    ma = np.full((V, K), np.nan)
    used_r = np.zeros((V, K), bool)
    used_m = np.zeros((V, K), bool)
    ar = np.arange(V)
    for _ in range(K):
        a = np.where(used_r[:, :, None] | used_m[:, None, :], np.inf, ang).reshape(V, -1)
        k = a.argmin(1)
        best = a[ar, k]
        ok = best <= MATCH
        i, j = k // K, k % K
        mi[ar[ok], i[ok]] = j[ok]
        ma[ar[ok], i[ok]] = best[ok]
        used_r[ar[ok], i[ok]] = True
        used_m[ar[ok], j[ok]] = True
    mi_full[:, :K], ma_full[:, :K] = mi, ma
    return mi_full, ma_full


def metrics(ref: dict, met: dict, sel: np.ndarray) -> dict:
    rc = np.minimum(ref["count"][sel], 3)
    mc = np.minimum(met["count"][sel], 3)
    conf = np.zeros((3, 4), int)
    for r in (1, 2, 3):
        for c in range(4):
            conf[r - 1, c] = int(((rc == r) & (mc == c)).sum())
    rv = ref["afd"][sel] > 0
    mv = met["afd"][sel] > 0
    mi, ma = match(ref["dirs"][sel], rv, met["dirs"][sel], mv)
    matched = mi >= 0
    rfr = ref["afd"][sel] / np.maximum(ref["afd"][sel].sum(1, keepdims=True), 1e-12)
    mfr = met["afd"][sel] / np.maximum(met["afd"][sel].sum(1, keepdims=True), 1e-12)
    vi, fi = np.nonzero(matched)
    mj = mi[vi, fi]
    x_fr, y_fr = mfr[vi, mj], rfr[vi, fi]
    x_raw, y_raw = met["afd"][sel][vi, mj], ref["afd"][sel][vi, fi]
    dom = matched[:, 0]
    out = {"n_vox": int(sel.sum()), "confusion_ref123_x_method0123": conf.tolist(),
           "count_agreement": float((rc == np.clip(mc, 0, 3)).mean()),
           "ref_fixels_matched": float(matched[rv].mean()),
           "method_false_fixels_per_vox": float((mv.sum(1) - matched.sum(1)).mean()),
           "ang_err_mean": float(np.nanmean(ma[matched])), "ang_err_median": float(np.nanmedian(ma[matched])),
           "frac_r": float(pearsonr(x_fr, y_fr)[0]) if len(x_fr) > 2 else None,
           "frac_rmse": float(np.sqrt(np.mean((x_fr - y_fr) ** 2))) if len(x_fr) else None,
           "raw_r": float(pearsonr(x_raw, y_raw)[0]) if len(x_raw) > 2 else None,
           "disp_rho_dominant": float(spearmanr(met["disp"][sel][dom, mi[dom, 0]], ref["disp"][sel][dom, 0])[0]) if dom.sum() > 2 else None}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--student", action="append", default=[])
    ap.add_argument("--fod", action="append", default=[])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    R = ROOT / "data_v14" / a.subject / "ref"
    mask = R / "wm_mask_fa02.nii.gz"
    ref = fixels(R / "fod/wmfod.nii.gz", mask, a.work / "ref_fixels")
    cross = ref["count"] >= 2
    allv = np.ones_like(cross)
    res = {"subject": a.subject, "tag": a.tag, "mask": str(mask), "match_deg": MATCH,
           "ref_count_frac_1_2_3+": [float((np.minimum(ref["count"], 3) == k).mean()) for k in (1, 2, 3)], "methods": {}}
    meths = {}
    for spec in a.student:
        n, p = spec.split("=", 1)
        meths[n] = student(Path(p), mask)
    for spec in a.fod:
        n, p = spec.split("=", 1)
        meths[n] = fixels(Path(p), mask, a.work / f"{n}_fixels")
    for n, met in meths.items():
        res["methods"][n] = {"wm": metrics(ref, met, allv), "crossing": metrics(ref, met, cross)}
        w, c = res["methods"][n]["wm"], res["methods"][n]["crossing"]
        print(f"{a.subject} {a.tag} {n}: count agree {w['count_agreement']:.3f} (cross {c['count_agreement']:.3f}) | "
              f"ang err {w['ang_err_mean']:.2f} (cross {c['ang_err_mean']:.2f}) | ref matched {w['ref_fixels_matched']:.3f} "
              f"false/vox {w['method_false_fixels_per_vox']:.3f} | frac r {w['frac_r']:.3f} rmse {w['frac_rmse']:.3f} "
              f"raw r {w['raw_r']:.3f} | disp rho {w['disp_rho_dominant']:.3f}", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
