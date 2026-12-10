"""Compare TractSeg outputs of methods with the TractSeg output of the independent reference DWI.

Per bundle (72 TractSeg bundles): Dice of the binary masks; along-bundle FA profile = mean FA (each DWI's own FA, inside
its own mask) in 20 bins along the principal axis of the REFERENCE bundle mask, then Pearson r and mean |dFA| between
method and reference profiles. Fibre coherence inside the reference bundle masks (union) from each DWI's own CSD peaks:
step +-2 voxels along the main peak, angle to the closest peak there (deg; lower = more coherent).
Usage: tract_metrics.py <ref_dir> <method_dir> [...] -> prints and writes <method_dir>/tract_metrics.json
"""
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np


def coherence(pk_path: Path, sel: np.ndarray, h: float = 2.0) -> float:
    img = nib.load(str(pk_path))
    pk = np.nan_to_num(np.asarray(img.dataobj, dtype=np.float32)).reshape(sel.shape + (-1, 3))
    amp = np.linalg.norm(pk, axis=-1)
    u = pk / np.maximum(amp[..., None], 1e-12)
    valid = (amp >= 0.5 * amp.max(-1, keepdims=True)) & (amp > 0)
    vox = np.argwhere(sel & valid[..., 0])
    p = u[tuple(vox.T)][:, 0]
    A = img.affine[:3, :3]
    step = p @ (np.linalg.inv(A) * np.linalg.norm(A, axis=0).min()).T * h
    out = []
    for sg in (1, -1):
        y = np.rint(vox + sg * step).astype(int)
        ok = np.all((y >= 0) & (y < np.array(sel.shape)), 1)
        q, qv = u[tuple(y[ok].T)], valid[tuple(y[ok].T)]
        c = np.where(qv, np.abs(np.einsum("nd,nkd->nk", p[ok], q)), 0).max(1)
        out.append(np.where(qv.any(1), np.degrees(np.arccos(c.clip(0, 1))), np.nan))
    return float(np.nanmean(np.concatenate(out)))


def bundles(d: Path) -> dict:
    img = nib.load(str(d / "bundle_segmentations.nii.gz")) if (d / "bundle_segmentations.nii.gz").exists() else None
    if img is not None:
        a = np.asarray(img.dataobj) > 0
        return {f"b{i}": a[..., i] for i in range(a.shape[-1])}
    return {p.name.replace(".nii.gz", ""): np.asarray(nib.load(str(p)).dataobj) > 0
            for p in sorted((d / "bundle_segmentations").glob("*.nii.gz"))}


def main():
    ref = Path(sys.argv[1])
    rb = bundles(ref)
    rfa = nib.load(str(ref / "fa.nii.gz")).get_fdata()
    union = np.any(np.stack(list(rb.values())), 0)
    ref_coh = coherence(ref / "peaks.nii.gz", union)
    for md in map(Path, sys.argv[2:]):
        mb = bundles(md)
        mfa = nib.load(str(md / "fa.nii.gz")).get_fdata()
        dice, rr, dfa = {}, [], []
        for k, r in rb.items():
            m = mb.get(k, np.zeros_like(r))
            dice[k] = float(2 * (r & m).sum() / max(r.sum() + m.sum(), 1))
            if r.sum() < 50 or m.sum() < 50:
                continue
            x = np.argwhere(r).astype(float)
            mu = x.mean(0)
            ax = np.linalg.svd(x - mu, full_matrices=False)[2][0]
            t = (x - mu) @ ax
            edges = np.quantile(t, np.linspace(0, 1, 21))
            tm = (np.argwhere(m) - mu) @ ax
            pr = [rfa[r][(t >= a) & (t <= b)].mean() for a, b in zip(edges[:-1], edges[1:])]
            pm = [mfa[m][(tm >= a) & (tm <= b)].mean() if ((tm >= a) & (tm <= b)).any() else np.nan
                  for a, b in zip(edges[:-1], edges[1:])]
            pr, pm = np.array(pr), np.array(pm)
            ok = np.isfinite(pr) & np.isfinite(pm)
            if ok.sum() >= 5:
                rr.append(np.corrcoef(pr[ok], pm[ok])[0, 1])
                dfa.append(np.abs(pr[ok] - pm[ok]).mean())
        res = {"mean_dice": float(np.mean(list(dice.values()))), "fa_profile_r": float(np.nanmean(rr)),
               "fa_profile_mae": float(np.mean(dfa)), "n_profiles": len(rr),
               "coherence_deg": coherence(md / "peaks.nii.gz", union), "ref_coherence_deg": ref_coh, "dice": dice}
        (md / "tract_metrics.json").write_text(json.dumps(res, indent=1))
        print(f"{md}: Dice {res['mean_dice']:.4f} FA-profile r {res['fa_profile_r']:.4f} MAE {res['fa_profile_mae']:.4f} "
              f"coherence {res['coherence_deg']:.2f} deg (ref {ref_coh:.2f})", flush=True)


if __name__ == "__main__":
    main()
