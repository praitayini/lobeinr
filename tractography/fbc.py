"""Spurious-streamline fraction by fiber-to-bundle coherence (Portegies et al. 2015, PLOS ONE 10:e0138122; Meesters 2016),
with DIPY's EnhancementKernel + FBCMeasures (dipy.tracking.fbcmeasures, DIPY >= 0.10; checked on 1.12.1).

Pipeline
  1. Load the .tck (RAS mm), map to the reference image's voxel grid (FBC's kernel and lattice are in voxel units).
  2. Draw a fixed random subsample of --n streamlines (default 20000, seed --seed). FBCMeasures is super-linear in
     the number of streamlines (dev R2b, 8 threads, loaded machine: 5k 36 s, 10k 214 s, 20k 1591 s), so 500k is
     infeasible. The spurious fraction is NOT sample-size invariant (same tractogram: 0.148 / 0.104 / 0.087 at
     5k / 10k / 20k; denser sets give more coherent neighbourhoods), so methods must be compared at the SAME n and
     seed; never compare numbers computed at different n. --n-check repeats at other sizes.
  3. Resample every streamline to ~1-voxel point spacing (FBC windows count points; tckgen steps are 0.5 voxel).
  4. Kernel D33 = 1.0, D44 = 0.02, t = 1.0 on repulsion100 (DIPY's FBC example and Meesters 2016 settings for ~1-2 mm
     data); LFBC averaged over max_windowsize = 7 points; streamlines shorter than min_fiberlength = 10 points
     (~12.5 mm, already below tckgen -minlength 20 mm) are not scored.
  5. Spurious = RFBC < --threshold (default 0.125, the DIPY example value; Portegies 2015 removes streamlines below a
     user-set epsilon of this order). Fractions at 0.05-0.20 and RFBC quantiles are stored so the threshold can be
     revisited without recomputing.
Output JSON: frac_spurious, frac_by_threshold, rfbc quantiles, n_total, n_sampled, n_scored, timing.
Usage: fbc.py TRACTOGRAM.tck REF.nii.gz [--out fbc.json] [--n 20000] [--threshold 0.125] [--n-check 10000,25000]
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import nibabel as nib
import numpy as np

THRS = (0.05, 0.075, 0.1, 0.125, 0.15, 0.2)


def resample(sl: np.ndarray, step: float = 1.0) -> np.ndarray:
    seg = np.linalg.norm(np.diff(sl, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    n = max(2, int(round(s[-1] / step)) + 1)
    t = np.linspace(0, s[-1], n)
    return np.column_stack([np.interp(t, s, sl[:, k]) for k in range(3)])


def run_fbc(streams: list, kernel, threads: int) -> np.ndarray:
    from dipy.tracking.fbcmeasures import FBCMeasures
    fbc = FBCMeasures(streams, kernel, min_fiberlength=10, max_windowsize=7, num_threads=threads, verbose=False)
    _, _, rfbc = fbc.get_points_rfbc_thresholded(0.0, emphasis=0.01, verbose=False)
    return np.asarray(rfbc, float)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tck", type=Path)
    ap.add_argument("ref", type=Path)
    ap.add_argument("--out", type=Path, default=Path("fbc.json"))
    ap.add_argument("--n", type=int, default=20000, help="streamlines sampled (0 = all)")
    ap.add_argument("--threshold", type=float, default=0.125)
    ap.add_argument("--seed", type=int, default=20261121)
    ap.add_argument("--n-check", default="", help="extra sample sizes for a stability check, e.g. 10000,25000")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("NT", "8")))
    ap.add_argument("--d33", type=float, default=1.0)
    ap.add_argument("--d44", type=float, default=0.02)
    ap.add_argument("--t", type=float, default=1.0)
    a = ap.parse_args()
    t0 = time.time()
    from dipy.denoise.enhancement_kernel import EnhancementKernel
    from dipy.io.streamline import load_tractogram
    sft = load_tractogram(str(a.tck), str(a.ref), bbox_valid_check=False)
    sft.to_vox()
    sft.to_corner()
    allsl = sft.streamlines
    N = len(allsl)
    t_load = time.time() - t0
    rng = np.random.default_rng(a.seed)
    order = rng.permutation(N)
    tk = time.time()
    kernel = EnhancementKernel(a.d33, a.d44, a.t, verbose=False)
    t_kernel = time.time() - tk
    res = {"tck": str(a.tck), "ref": str(a.ref), "n_total": N, "threshold": a.threshold, "seed": a.seed,
           "kernel": {"D33": a.d33, "D44": a.d44, "t": a.t, "orientations": "repulsion100"},
           "min_fiberlength_pts": 10, "max_windowsize": 7, "resample_step_vox": 1.0, "threads": a.threads,
           "seconds": {"load": t_load, "kernel": t_kernel}}
    sizes = [a.n or N] + [int(x) for x in a.n_check.split(",") if x]
    for k, n in enumerate(sizes):
        n = min(n, N)
        ts = time.time()
        streams = [resample(np.asarray(allsl[i], float)) for i in order[:n]]
        rf = run_fbc(streams, kernel, a.threads)
        dt = time.time() - ts
        entry = {"n_sampled": n, "n_scored": int(rf.size), "frac_spurious": float((rf < a.threshold).mean()),
                 "frac_by_threshold": {str(t): float((rf < t).mean()) for t in THRS},
                 "rfbc_quantiles": {str(q): float(np.quantile(rf, q)) for q in (0.01, 0.05, 0.1, 0.25, 0.5)},
                 "rfbc_mean": float(rf.mean()), "fbc_seconds": dt}
        print(f"n={n}: scored {rf.size}, frac RFBC<{a.threshold} = {entry['frac_spurious']:.4f}, "
              f"median RFBC {entry['rfbc_quantiles']['0.5']:.3f}, {dt:.0f}s", flush=True)
        if k == 0:
            res.update(entry)
        else:
            res.setdefault("check", []).append(entry)
    res["seconds"]["total"] = time.time() - t0
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    print(f"wrote {a.out} ({res['seconds']['total']:.0f}s)")


if __name__ == "__main__":
    main()
