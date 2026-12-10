"""Decomposition-layer lobe readout of an own fODF, with post-rules, scored vs ref_f2f (WM = ref FA>0.2) in-process.
No MRtrix in the readout: lobes come from decomp.Decomposer (K lobes, n_it Newton steps, n_ref refinement passes) on the
model's own order-8 SH (fod_sh.nii.gz, v11 basis, bvec frame), over the WM scoring mask only.
Post-rules (all thresholds, i.e. differentiable-in-principle as soft gates):
  merge M deg: lobe pairs within M deg merge (masses add; direction = mass-weighted axial mean if mode avg, else the
               larger lobe's); drop: lobe mass fraction w/sum(w) < FR, w < RMAX x max w, fODF value at the lobe axis < AABS (AABS < 0: the lobe's own amplitude < |AABS|).
  Dispersion (fod2fixel -disp definition = lobe mass / peak amplitude): 'watson' = 1/unit_peak_amp(kappa) of the lobe
  (merged lobe: the larger lobe's kappa); 'data' = w / fODF(u) (peak amplitude of the full fODF at the lobe axis).
Usage: dec_ro2.py --run NAME=FOD_SH[:mrtrix for a tournier07 scanner-frame fODF] [--run ...] --dec K,IT,REF [--dec ...] --rules RULESPEC... --out JSON
  RULESPEC = M:mode:FR:RMAX:AABS:disp, e.g. 25:keep:0:0.2:0:watson (= the lobe_slots baseline rule)
Decompositions are cached in idea2/decro/<run>/dec_K{K}_it{IT}_ref{REF}.npz.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

V14 = Path(__file__).resolve().parents[3]
I = V14 / "b_midl/e2e"
sys.path[:0] = [str(V14), str(V14 / "b_midl/fiberscore"), str(I / "code")]
from decomp import Decomposer  # noqa: E402
from fixel_val_v14 import MAXF, ROOT, fixels, metrics  # noqa: E402
from model_v11 import sh_basis  # noqa: E402
from predict_v14 import bvec_to_scanner, desc_to_mrtrix_matrix  # noqa: E402
from score_B import extra, unit_peak_amp  # noqa: E402

S = "hcp_sub100610"


def decompose(fod: Path, run: str, K: int, it: int, ref: int, mask: np.ndarray) -> dict:
    p = I / "decro" / run / f"dec_K{K}_it{it}_ref{ref}.npz"
    if p.exists():
        return dict(np.load(p))
    if str(fod).endswith(":mrtrix"):                                     # MRtrix tournier07 scanner frame -> v11 bvec frame
        im = nib.load(str(fod)[:-7])
        f = np.asarray(im.dataobj, np.float32)[mask][:, :45] @ np.linalg.inv(desc_to_mrtrix_matrix(im.affine)).astype(np.float32)
    else:
        f = np.asarray(nib.load(str(fod)).dataobj, np.float32)[mask][:, :45]
    D = Decomposer(K, it, ref)
    u, w, k = [], [], []
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, len(f), 8192):
            d = D(torch.from_numpy(f[s:s + 8192]))
            u.append(d["u"].numpy()); w.append(d["w"].numpy()); k.append(d["kappa"].numpy())
    u, w, k = np.concatenate(u), np.concatenate(w), np.concatenate(k)
    B = sh_basis(u.reshape(-1, 3).astype(np.float64), 8)[0].reshape(len(f), K, 45)
    fu = np.einsum("vkc,vc->vk", B, f).astype(np.float32)               # full fODF value at each lobe axis
    amp1 = np.zeros_like(k)
    on = k > 0
    amp1[on] = unit_peak_amp(k[on].astype(np.float64), np.zeros(on.sum()))
    z = {"u": u, "w": w, "kappa": k, "fu": fu, "amp1": amp1, "sec": np.float32(time.time() - t0)}
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p, **z)
    return z


def apply_rule(z: dict, M: float, mode: str, FR: float, RMAX: float, AABS: float, disp: str):
    u, w, amp1, fu = z["u"].copy(), z["w"].copy(), z["amp1"].copy(), z["fu"]
    w = np.where(w > 0, w, 0)
    o = np.argsort(-w, 1)
    u, w, amp1, fu = (np.take_along_axis(u, o[..., None], 1), np.take_along_axis(w, o, 1),
                      np.take_along_axis(amp1, o, 1), np.take_along_axis(fu, o, 1))
    A = w * amp1                                                         # lobe's own peak amplitude
    K = w.shape[1]
    if M > 0:
        cs = math.cos(math.radians(M))
        for j in range(1, K):
            for i in range(j):
                dot = (u[:, i] * u[:, j]).sum(-1)
                c = (np.abs(dot) >= cs) & (w[:, i] > 0) & (w[:, j] > 0)
                if mode == "avg":
                    v = w[c, i, None] * u[c, i] + w[c, j, None] * np.sign(dot[c])[:, None] * u[c, j]
                    u[c, i] = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
                w[c, i] += w[c, j]
                A[c, i] += A[c, j] * np.abs(dot[c]) ** 8
                w[c, j] = 0
    tot = w.sum(1, keepdims=True)
    G = fu if AABS >= 0 else A                                           # AABS >= 0: fODF value at the axis (as FMLS)
    low = (G < abs(AABS)) & (AABS != 0)
    drop = (w < FR * np.maximum(tot, 1e-12)) | (w < RMAX * w.max(1, keepdims=True)) | low
    drop[:, 0] = ~(w[:, 0] > 0) | low[:, 0]                              # dominant lobe dropped only by the amplitude gate
    w[drop] = 0
    if disp == "watson":
        d = np.where(amp1 > 0, 1.0 / np.maximum(amp1, 1e-12), 0)
    else:
        d = np.where(fu > 1e-6, w / np.maximum(fu, 1e-6), np.nan)
    o = np.argsort(-w, 1)
    u, w, d = np.take_along_axis(u, o[..., None], 1), np.take_along_axis(w, o, 1), np.take_along_axis(d, o, 1)
    return u, w, d


def to_met(u, w, d, affine) -> dict:
    V, K = w.shape
    us = bvec_to_scanner(u.reshape(-1, 3), affine).reshape(V, K, 3)
    k = min(K, MAXF)
    D, Af, Sd = np.zeros((V, MAXF, 3), np.float32), np.zeros((V, MAXF), np.float32), np.zeros((V, MAXF), np.float32)
    D[:, :k], Af[:, :k], Sd[:, :k] = us[:, :k], w[:, :k], np.where(w[:, :k] > 0, d[:, :k], 0)
    D[Af == 0] = 0
    return {"dirs": D, "afd": Af, "disp": Sd, "count": (Af > 0).sum(1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--dec", action="append", required=True)
    ap.add_argument("--rules", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    torch.set_num_threads(8)
    R = ROOT / "data_v14" / S / "ref"
    mpath = R / "wm_mask_fa02.nii.gz"
    img = nib.load(str(mpath))
    mask = img.get_fdata() > 0
    ref = fixels(R / "fod/wmfod.nii.gz", mpath, V14 / "b_midl/fiberscore/work" / S / "ref_fixels")
    allv = np.ones(mask.sum(), bool)
    res = json.loads(a.out.read_text()) if a.out.exists() else {}
    for spec in a.run:
        run, fod = spec.split("=", 1)
        for ds in a.dec:
            K, it, rf = map(int, ds.split(","))
            z = decompose(Path(fod), run, K, it, rf, mask)
            for rs in a.rules:
                M, mode, FR, RMAX, AABS, disp = rs.split(":")
                key = f"{run}|K{K}_it{it}_ref{rf}|{rs}"
                if key in res:
                    continue
                u, w, d = apply_rule(z, float(M), mode, float(FR), float(RMAX), float(AABS), disp)
                m = metrics(ref, to_met(u, w, d, img.affine), allv)
                m.update(extra(ref, to_met(u, w, d, img.affine), allv))
                r = {k: m[k] for k in ("count_agreement", "method_false_fixels_per_vox", "fixel_f1", "fixel_recall",
                                       "fixel_precision", "frac_r", "disp_rho_dominant", "disp_rho_dd", "ang_err_mean")}
                r["dec_sec"] = float(z["sec"])
                res[key] = r
                print(f"{key:70s} count {r['count_agreement']:.3f} false {r['method_false_fixels_per_vox']:.3f} "
                      f"F1 {r['fixel_f1']:.3f} frac r {r['frac_r']:.3f} disp {r['disp_rho_dominant']:.3f}", flush=True)
                a.out.parent.mkdir(parents=True, exist_ok=True)
                a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
