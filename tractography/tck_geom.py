"""Streamline geometry of a .tck: length distribution and sharp-turn fraction.
Turn angle = angle between successive chords of ~2 mm (points resampled at 1 mm along arc length, chord = 2 points).
Usage: tck_geom.py TCK OUT_JSON [--max N]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tck", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--max", type=int, default=200000)
    a = ap.parse_args()
    sl = nib.streamlines.load(str(a.tck)).streamlines
    n = len(sl)
    rng = np.random.default_rng(0)
    idx = rng.choice(n, min(n, a.max), replace=False) if n > a.max else np.arange(n)
    L, mx = [], []
    for i in idx:
        p = np.asarray(sl[i], np.float64)
        seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
        s = np.concatenate([[0], np.cumsum(seg)])
        L.append(s[-1])
        if s[-1] < 6:
            mx.append(0.0)
            continue
        t = np.arange(0, s[-1], 1.0)
        q = np.stack([np.interp(t, s, p[:, k]) for k in range(3)], 1)[::2]
        d = np.diff(q, axis=0)
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        c = (d[1:] * d[:-1]).sum(1).clip(-1, 1)
        mx.append(float(np.degrees(np.arccos(c)).max()) if len(c) else 0.0)
    L, mx = np.array(L), np.array(mx)
    res = {"tck": str(a.tck), "n_total": n, "n_analysed": int(len(idx)),
           "length_mean": float(L.mean()), "length_median": float(np.median(L)),
           "length_p10": float(np.percentile(L, 10)), "length_p90": float(np.percentile(L, 90)),
           "frac_len_lt30": float((L < 30).mean()), "frac_len_gt200": float((L > 200).mean()),
           "frac_maxturn_gt45": float((mx > 45).mean()), "frac_maxturn_gt60": float((mx > 60).mean()),
           "frac_maxturn_gt90": float((mx > 90).mean()), "maxturn_median": float(np.median(mx))}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items() if k != "tck"}))


if __name__ == "__main__":
    main()
