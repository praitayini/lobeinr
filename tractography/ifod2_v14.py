"""Tractography validation B: iFOD2 on a method's SH fODF vs iFOD2 on the reference fODF, compared bundle-wise.

Tracking (identical for method and reference): tckgen -algorithm iFOD2, seeds uniform random in the reference WM mask
(ref FA > 0.2, <ref-dir>/wm_mask_fa02_ref.nii.gz), -mask = brain mask, -select N, -cutoff 0.1, -angle 45,
-minlength 20 -maxlength 250 mm, default step (0.5 voxel), MRTRIX_RNG_SEED fixed. Before tracking each method fODF is
rescaled by a single factor so that its median l=0 coefficient inside the seed mask equals the reference's, so one
amplitude cutoff means the same thing for every fODF (factor saved in the result).
Bundles: TractSeg reference bundle masks and ending masks (tractseg_v14.py --reference --endings). A streamline is
assigned to a bundle when its two endpoints lie in the bundle's begin and end masks (either order; masks dilated by
one voxel) and at least 50% of its points lie inside the bundle mask (dilated by one voxel). This is the TractSeg
endings-based filter; it is stricter than tckedit -include of the bundle mask, which accepts any streamline touching
it. Both tractograms are filtered with the same reference masks.
Metrics per bundle (72): streamline counts; Dice of the binarized track-density maps (TDI > 0) and TDI Pearson r over
the union of visited voxels (TDI normalized by the bundle's streamline count); along-bundle FA profile (20 bins along
the reference bundle mask's principal axis, mean FA of the streamline points per bin; reference FA map for the
reference tractogram, --fa for the method, default the method's tractseg_v14 FA or else the reference FA), r and MAE.
Whole brain: TDI Dice and r, fraction of streamlines assigned to any bundle.

Usage
  ifod2_v14.py --subject S --tag T --reference [-n 500000]
  ifod2_v14.py --subject S --tag T --name NAME --fod F[:descoteaux07|tournier07] [--fa FA] [-n 500000]
  common: [--layout] [--data-dir] [--mask] [--ref-dir] [--out-root] [--seed 20261110] [--keep-tck] [--force]
Outputs: <out-root>/ifod2/<S>/reference_<N>/ and <out-root>/ifod2/<S>/<T>/<NAME>_<N>/{tracks.tck, tdi.nii.gz,
  bundle_counts.json, ifod2_metrics.json, timing.json}.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import binary_dilation

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "evaluation")]
import score_v14 as sv  # noqa: E402

NT = os.environ.get("NT", "8")
PARAMS = ["-algorithm", "iFOD2", "-cutoff", "0.1", "-angle", "45", "-minlength", "20", "-maxlength", "250"]
NBIN, MIN_STREAMLINES = 20, 10


def run(cmd, env=None):
    subprocess.run([str(c) for c in cmd], check=True, env=env or sv.ENV)


def ranges(starts: np.ndarray, lens: np.ndarray) -> np.ndarray:
    """Concatenate np.arange(s, s + l) for every (s, l) without a Python loop."""
    tot = int(lens.sum())
    if tot == 0:
        return np.zeros(0, np.int64)
    rep = np.repeat(starts - np.concatenate([[0], np.cumsum(lens)[:-1]]), lens)
    return rep + np.arange(tot)


def scaled_fod(fod: str, ref_fod: Path, seed_mask: np.ndarray, out: Path) -> float:
    f, basis = fod.rsplit(":", 1) if fod.endswith((":tournier07", ":descoteaux07")) else (fod, "descoteaux07")
    tmp = out.parent / "fod_tournier.nii.gz"
    (sv.own_to_mrtrix if basis == "descoteaux07" else sv.copy_mrtrix)(Path(f), tmp)
    img = nib.load(str(tmp))
    a = np.asarray(img.dataobj, dtype=np.float32)
    r0 = np.asarray(nib.load(str(ref_fod)).dataobj, dtype=np.float32)[..., 0][seed_mask]
    k = float(np.median(r0) / np.median(a[..., 0][seed_mask]))
    nib.save(nib.Nifti1Image(np.nan_to_num(a * k), img.affine), str(out))
    tmp.unlink()
    return k


class Tracks:
    def __init__(self, tck: Path, ref_img):
        t0 = time.time()
        sl = nib.streamlines.load(str(tck)).streamlines
        self.off = np.asarray(sl._offsets, dtype=np.int64)
        self.len = np.asarray(sl._lengths, dtype=np.int64)
        pts = np.asarray(sl._data, dtype=np.float32)
        ijk = np.rint(pts @ np.linalg.inv(ref_img.affine)[:3, :3].T + np.linalg.inv(ref_img.affine)[:3, 3]).astype(np.int32)
        shp = np.array(ref_img.shape[:3])
        np.clip(ijk, 0, shp - 1, out=ijk)
        self.shape = tuple(shp)
        self.vid = np.ravel_multi_index(ijk.T, self.shape).astype(np.int64)
        self.start = self.vid[self.off]
        self.end = self.vid[self.off + self.len - 1]
        self.n = len(self.off)
        self.load_s = time.time() - t0

    def tdi(self, idx: np.ndarray | None = None) -> np.ndarray:
        if idx is None:
            idx = np.arange(self.n)
        p = ranges(self.off[idx], self.len[idx])
        sid = np.repeat(np.arange(len(idx)), self.len[idx])
        pair = np.unique(sid * np.int64(np.prod(self.shape)) + self.vid[p])
        return np.bincount(pair % np.prod(self.shape), minlength=int(np.prod(self.shape))).reshape(self.shape)

    def assign(self, b: np.ndarray, e: np.ndarray, m: np.ndarray) -> np.ndarray:
        bf, ef, mf = b.ravel(), e.ravel(), m.ravel()
        cand = np.flatnonzero((bf[self.start] & ef[self.end]) | (ef[self.start] & bf[self.end]))
        if len(cand) == 0:
            return cand
        p = ranges(self.off[cand], self.len[cand])
        inside = np.add.reduceat(mf[self.vid[p]].astype(np.int64), np.concatenate([[0], np.cumsum(self.len[cand])[:-1]]))
        return cand[inside >= 0.5 * self.len[cand]]

    def profile(self, idx: np.ndarray, fa: np.ndarray, mu: np.ndarray, ax: np.ndarray, edges: np.ndarray) -> np.ndarray:
        p = ranges(self.off[idx], self.len[idx])
        xyz = np.stack(np.unravel_index(self.vid[p], self.shape), 1).astype(np.float64)
        t = (xyz - mu) @ ax
        v = fa.ravel()[self.vid[p]]
        k = np.clip(np.searchsorted(edges, t, side="right") - 1, 0, NBIN - 1)
        inr = (t >= edges[0]) & (t <= edges[-1])
        s = np.bincount(k[inr], v[inr], NBIN)
        n = np.bincount(k[inr], minlength=NBIN)
        return np.where(n > 0, s / np.maximum(n, 1), np.nan)


def bundle_masks(ts: Path) -> dict:
    out = {}
    for p in sorted((ts / "bundle_segmentations").glob("*.nii.gz")):
        n = p.name.replace(".nii.gz", "")
        bm = np.asarray(nib.load(str(p)).dataobj) > 0
        eb, ee = ts / "endings_segmentations" / f"{n}_b.nii.gz", ts / "endings_segmentations" / f"{n}_e.nii.gz"
        if not (eb.exists() and ee.exists()):
            continue
        out[n] = {"mask": bm, "b": binary_dilation(np.asarray(nib.load(str(eb)).dataobj) > 0),
                  "e": binary_dilation(np.asarray(nib.load(str(ee)).dataobj) > 0), "mask_d": binary_dilation(bm)}
    return out


def track(fod: Path, seed: Path, mask: Path, n: int, rng_seed: int, out: Path) -> float:
    t0 = time.time()
    env = dict(sv.ENV, MRTRIX_RNG_SEED=str(rng_seed))
    run(["tckgen", fod, out, *PARAMS, "-seed_image", seed, "-mask", mask, "-select", str(n), "-nthreads", NT,
         "-quiet", "-force"], env=env)
    return time.time() - t0


def assign_all(T: Tracks, B: dict) -> dict:
    return {k: T.assign(v["b"], v["e"], v["mask_d"]) for k, v in B.items()}


def dice(a, b):
    return float(2 * (a & b).sum() / max(a.sum() + b.sum(), 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subject", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--layout", choices=["v12", "v14"], default="v12")
    ap.add_argument("--data-dir", type=Path)
    ap.add_argument("--mask", type=Path)
    ap.add_argument("--ref-dir", type=Path)
    ap.add_argument("--ref-tract-dir", type=Path, help="reference TractSeg dir (default <out-root>/tractseg/<S>/reference)")
    ap.add_argument("--out-root", type=Path, default=sv.ROOT / "results_v14/eval/ref_v11indep")
    ap.add_argument("--reference", action="store_true")
    ap.add_argument("--name")
    ap.add_argument("--fod")
    ap.add_argument("--fa", type=Path)
    ap.add_argument("-n", type=int, default=500000)
    ap.add_argument("--seed", type=int, default=20261110)
    ap.add_argument("--keep-tck", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    for k in ("ref_sh", "wm_mask", "ref_dwi_dir", "ref_shfit"):
        setattr(a, k, None)
    c = sv.Ctx(a)
    ts = a.ref_tract_dir or a.out_root / "tractseg" / c.S / "reference"
    seed = c.wm_mask
    base = a.out_root / "ifod2" / c.S
    rdir = base / f"reference_{a.n}"
    ref_img = nib.load(str(c.refs["msmt"][0]))
    tm = {}

    if a.reference or not (rdir / "tracks.tck").exists():
        rdir.mkdir(parents=True, exist_ok=True)
        if a.force or not (rdir / "tracks.tck").exists():
            tm["tckgen"] = track(c.refs["msmt"][0], seed, c.mask, a.n, a.seed, rdir / "tracks.tck")
            (rdir / "timing.json").write_text(json.dumps(tm, indent=1))
        if a.reference:
            print(f"reference tracks {rdir}: {tm}")
            return

    assert a.name and a.fod
    o = base / c.T / f"{a.name}_{a.n}"
    if (o / "ifod2_metrics.json").exists() and not a.force:
        print(f"exists {o}")
        return
    o.mkdir(parents=True, exist_ok=True)
    sm = np.asarray(nib.load(str(seed)).dataobj) > 0
    t0 = time.time()
    k = scaled_fod(a.fod, c.refs["msmt"][0], sm, o / "fod_scaled.nii.gz")
    tm["scale"] = time.time() - t0
    tm["tckgen"] = track(o / "fod_scaled.nii.gz", seed, c.mask, a.n, a.seed, o / "tracks.tck")
    (o / "fod_scaled.nii.gz").unlink()

    t0 = time.time()
    B = bundle_masks(ts)
    assert len(B) == 72, f"{len(B)} bundles with endings in {ts} (run tractseg_v14.py --reference --endings)"
    R, Mt = Tracks(rdir / "tracks.tck", ref_img), Tracks(o / "tracks.tck", ref_img)
    tm["load"] = time.time() - t0
    t0 = time.time()
    ra, ma = assign_all(R, B), assign_all(Mt, B)
    tm["assign"] = time.time() - t0
    ref_fa = nib.load(str(ts / "fa.nii.gz")).get_fdata()
    mfa_p = a.fa or (a.out_root / "tractseg" / c.S / c.T / a.name / "fa.nii.gz")
    if not Path(mfa_p).exists():
        alt = a.out_root / "tractseg" / c.S / c.T / f"{a.name}_own" / "fa.nii.gz"
        mfa_p = alt if alt.exists() else ts / "fa.nii.gz"
    mfa = nib.load(str(mfa_p)).get_fdata()

    t0 = time.time()
    per, rr, mae, dd, tr = {}, [], [], [], []
    for name, v in B.items():
        ri, mi = ra[name], ma[name]
        d = {"n_ref": int(len(ri)), "n_method": int(len(mi))}
        if len(ri) >= MIN_STREAMLINES and len(mi) >= MIN_STREAMLINES:
            tr_, tm_ = R.tdi(ri), Mt.tdi(mi)
            u = (tr_ > 0) | (tm_ > 0)
            d["tdi_dice"] = dice(tr_ > 0, tm_ > 0)
            d["tdi_r"] = float(np.corrcoef(tr_[u] / len(ri), tm_[u] / len(mi))[0, 1])
            x = np.argwhere(v["mask"]).astype(np.float64)
            mu = x.mean(0)
            ax_ = np.linalg.svd(x - mu, full_matrices=False)[2][0]
            edges = np.quantile((x - mu) @ ax_, np.linspace(0, 1, NBIN + 1))
            pr, pm = R.profile(ri, ref_fa, mu, ax_, edges), Mt.profile(mi, mfa, mu, ax_, edges)
            ok = np.isfinite(pr) & np.isfinite(pm)
            if ok.sum() >= 5:
                d["fa_profile_r"] = float(np.corrcoef(pr[ok], pm[ok])[0, 1])
                d["fa_profile_mae"] = float(np.abs(pr[ok] - pm[ok]).mean())
                rr.append(d["fa_profile_r"])
                mae.append(d["fa_profile_mae"])
            dd.append(d["tdi_dice"])
            tr.append(d["tdi_r"])
        per[name] = d
    wr, wm = R.tdi(), Mt.tdi()
    u = (wr > 0) | (wm > 0)
    nref = np.array([per[b]["n_ref"] for b in per])
    nm = np.array([per[b]["n_method"] for b in per])
    res = {"subject": c.S, "tag": c.T, "method": a.name, "fod": a.fod, "n_select": a.n, "rng_seed": a.seed,
           "params": PARAMS, "fod_scale": k, "seed_mask": str(seed), "tract_mask": str(c.mask), "ref_tractseg": str(ts),
           "method_fa": str(mfa_p), "n_bundles_scored": len(dd),
           "n_bundles_ref_ge10": int((nref >= MIN_STREAMLINES).sum()), "n_bundles_method_ge10": int((nm >= MIN_STREAMLINES).sum()),
           "mean_tdi_dice": float(np.mean(dd)), "mean_tdi_r": float(np.mean(tr)),
           "fa_profile_r": float(np.nanmean(rr)), "fa_profile_mae": float(np.mean(mae)),
           "frac_assigned_ref": float(len(np.unique(np.concatenate(list(ra.values())))) / R.n),
           "frac_assigned_method": float(len(np.unique(np.concatenate(list(ma.values())))) / Mt.n),
           "streamline_ratio_median": float(np.median(nm[nref >= MIN_STREAMLINES] / nref[nref >= MIN_STREAMLINES])),
           "wholebrain_tdi_dice": dice(wr > 0, wm > 0),
           "wholebrain_tdi_r": float(np.corrcoef(wr[u], wm[u])[0, 1]), "per_bundle": per}
    tm["metrics"] = time.time() - t0
    res["timing"] = tm
    nib.save(nib.Nifti1Image(wm.astype(np.float32), ref_img.affine), str(o / "tdi.nii.gz"))
    if not (rdir / "tdi.nii.gz").exists():
        nib.save(nib.Nifti1Image(wr.astype(np.float32), ref_img.affine), str(rdir / "tdi.nii.gz"))
        (rdir / "bundle_counts.json").write_text(json.dumps({b: per[b]["n_ref"] for b in per}, indent=1))
    (o / "ifod2_metrics.json").write_text(json.dumps(res, indent=1))
    if not a.keep_tck:
        (o / "tracks.tck").unlink()
    print(f"{a.name}: bundles {len(dd)}/72 TDI Dice {res['mean_tdi_dice']:.4f} r {res['mean_tdi_r']:.4f} "
          f"FA-profile r {res['fa_profile_r']:.4f} MAE {res['fa_profile_mae']:.4f} wholebrain Dice "
          f"{res['wholebrain_tdi_dice']:.4f} r {res['wholebrain_tdi_r']:.4f} assigned {res['frac_assigned_method']:.3f} "
          f"(ref {res['frac_assigned_ref']:.3f}) scale {k:.3f} | {tm}", flush=True)


if __name__ == "__main__":
    main()
