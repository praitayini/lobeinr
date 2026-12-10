"""DTI agreement of a method's predicted DWI with the reference DTI (eval v14).

Tensor fit: MRtrix dwi2tensor (weighted linear + iterated) on the b0 + b1000 volumes inside the brain mask, for the
reference (ref DWI, all its b0 + b1000 volumes; cached in <out-root>/common/<S>/ref_dti_*.nii.gz) and for each method:
  method   predicted_full at every scored b1000 direction (train + val + test) + the measured input b0 volumes
  P0       the measured b0 + train + val b1000 volumes of the input (no prediction)
Before fitting, every DWI (method, P0, reference) has its DW signal floored at 1% of the voxel's mean b0.
Metrics in WM (ref wm_mask_fa02 AND the signal mask): FA, MD, AD, RD -> RMSE, mean bias (method - ref), Pearson r,
Spearman r;
V1 median / mean angle (deg). Output <out-root>/dti/<S>/<T>/<NAME>.json.

Usage: dti_v14.py --layout v14 --subject S --tag T --ref-dir R --mask M --signal-mask SM --out-root O
                  (--method NAME=DIR ... | --p0)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score_v14 as sv  # noqa: E402

MAPS = ("fa", "md", "ad", "rd")
FLOOR = 0.01


def tensor(dwi: Path, bvec: Path, bval: Path, vols: np.ndarray, mask: Path, out: Path):
    """Tensor of the selected volumes; DW signal floored at FLOOR x the voxel's mean b0 (log-linear fits turn
    non-positive predictions into extreme MD/AD/RD outliers). The same floor is applied to every DWI, ref included."""
    out.mkdir(parents=True, exist_ok=True)
    img = nib.load(str(dwi))
    b = np.loadtxt(bval)
    vols = np.asarray(vols)
    a = np.asarray(img.dataobj, dtype=np.float32)[..., vols]
    b0 = a[..., b[vols] < 50].mean(-1)
    dwk = b[vols] >= 50
    a[..., dwk] = np.maximum(a[..., dwk], FLOOR * b0[..., None])
    g = np.loadtxt(bvec)
    g = g if g.shape[0] == 3 else g.T
    np.savetxt(out / "sel.bval", b[vols][None], fmt="%g")
    np.savetxt(out / "sel.bvec", g[:, vols], fmt="%.8f")
    sv.save_like(a, img, out / "sel.nii")
    del a
    tmp = out / "dwi.mif"
    sv.sh(["mrconvert", out / "sel.nii", tmp, "-fslgrad", out / "sel.bvec", out / "sel.bval", "-quiet", "-force"])
    for f in ("sel.nii", "sel.bval", "sel.bvec"):
        (out / f).unlink()
    sv.sh(["dwi2tensor", tmp, out / "dt.mif", "-mask", mask, "-quiet", "-force", "-nthreads", sv.NT])
    sv.sh(["tensor2metric", out / "dt.mif", "-fa", out / "fa.nii.gz", "-adc", out / "md.nii.gz", "-ad", out / "ad.nii.gz",
           "-rd", out / "rd.nii.gz", "-vector", out / "v1.nii.gz", "-quiet", "-force"])
    tmp.unlink()
    (out / "dt.mif").unlink()


def b1000_vols(bval: np.ndarray, pool: np.ndarray) -> np.ndarray:
    return np.array([i for i in pool if bval[i] < 50 or abs(bval[i] - 1000) < 100])


def compare(ref: Path, m: Path, wm: np.ndarray) -> dict:
    r = {}
    for k in MAPS:
        a = nib.load(str(ref / f"{k}.nii.gz")).get_fdata()[wm]
        b = nib.load(str(m / f"{k}.nii.gz")).get_fdata()[wm]
        ok = np.isfinite(a) & np.isfinite(b)
        a, b = a[ok], b[ok]
        r[k] = {"rmse": float(np.sqrt(np.mean((b - a) ** 2))), "bias": float(np.mean(b - a)),
                "r": float(np.corrcoef(a, b)[0, 1]), "spearman": float(spearmanr(a, b)[0]), "ref_mean": float(a.mean())}
    u = nib.load(str(ref / "v1.nii.gz")).get_fdata()[wm]
    v = nib.load(str(m / "v1.nii.gz")).get_fdata()[wm]
    c = np.abs((u * v).sum(1)) / np.maximum(np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1), 1e-12)
    ang = np.degrees(np.arccos(np.clip(c, 0, 1)))
    r["v1_angle_median"], r["v1_angle_mean"] = float(np.median(ang)), float(ang.mean())
    r["n_wm"] = int(wm.sum())
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("subject", "tag"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--layout", default="v14")
    ap.add_argument("--data-dir", type=Path)
    ap.add_argument("--mask", type=Path)
    ap.add_argument("--signal-mask", type=Path)
    ap.add_argument("--ref-dir", type=Path)
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--method", action="append", default=[])
    ap.add_argument("--p0", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    for k in ("ref_sh", "wm_mask", "ref_dwi_dir", "ref_shfit"):
        setattr(a, k, None)
    c = sv.Ctx(a)
    rd = c.common / "ref_dti_floor"
    with sv.locked(c.common / ".lock_dti"):
        if not (rd / "v1.nii.gz").exists():
            rdw, rbval, rbvec = c.ref_dwi
            rb = np.loadtxt(rbval)
            tensor(rdw, rbvec, rbval, b1000_vols(rb, np.arange(len(rb))), c.mask, rd)
    wm = (nib.load(str(c.wm_mask)).get_fdata() > 0) & (nib.load(str(a.signal_mask or c.mask)).get_fdata() > 0)
    od = a.out_root / "dti" / c.S / c.T
    od.mkdir(parents=True, exist_ok=True)
    jobs = ([("P0", None)] if a.p0 else []) + [tuple(s.split("=", 1)) for s in a.method]
    for name, d in jobs:
        jp = od / f"{name}.json"
        if jp.exists() and not a.force and (d is None or jp.stat().st_mtime > (Path(d) / "predicted_full.nii.gz").stat().st_mtime):
            continue
        t0 = time.time()
        w = c.fodf / name / "dti_tmp"
        if d is None:
            tensor(c.dwi, c.bvec_f, c.bval_f, b1000_vols(c.bval, c.M), c.mask, w)
            src = "measured b0 + train + val"
        else:
            img = nib.load(str(c.dwi))
            a_ = np.asarray(img.dataobj, dtype=np.float32)
            p = np.asarray(nib.load(str(Path(d) / "predicted_full.nii.gz")).dataobj, dtype=np.float32)
            dw = np.setdiff1d(c.SC, c.b0)
            a_[..., dw] = p[..., dw]
            w.mkdir(parents=True, exist_ok=True)
            sv.save_like(a_, img, w / "pred.nii")
            del a_, p
            tensor(w / "pred.nii", c.bvec_f, c.bval_f, b1000_vols(c.bval, c.SC), c.mask, w)
            (w / "pred.nii").unlink()
            src = f"{d}/predicted_full (b1000, all scored directions) + measured b0"
        r = compare(rd, w, wm)
        r.update({"subject": c.S, "tag": c.T, "method": name, "src": src, "ref_dti": str(rd),
                  "wm": f"{c.wm_mask} AND {a.signal_mask or c.mask}", "seconds": time.time() - t0})
        jp.write_text(json.dumps(r, indent=1))
        for f_ in w.iterdir():
            f_.unlink()
        w.rmdir()
        print(f"{c.S} {c.T} {name} DTI: FA rmse {r['fa']['rmse']:.4f} r {r['fa']['r']:.4f} | MD rmse {r['md']['rmse']:.2e} "
              f"r {r['md']['r']:.4f} | AD r {r['ad']['r']:.4f} RD r {r['rd']['r']:.4f} | V1 med {r['v1_angle_median']:.2f} deg",
              flush=True)


if __name__ == "__main__":
    main()
