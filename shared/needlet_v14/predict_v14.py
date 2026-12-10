"""Needlet v14 outputs for every mask_full voxel.

OUT/predicted_full.nii.gz   MAP-K prediction, raw scale (attenuation >= 0 x max(mean b0, 50)), measured b0 volumes
OUT/fod_sh.nii.gz           MAP-K fODF, 45 coefs, v11 basis (DIPY descoteaux07 legacy=False, bvec frame; scorer input)
OUT/wmfod.nii.gz            the same fODF in MRtrix tournier07, scanner frame
OUT/peaks.nii.gz            9 channels, w_k u_k of the MAP-K lobes (descending w, scanner frame; sh2peaks layout)
OUT/k_posterior.nii.gz      p(K = 1, 2, 3 | training residuals); OUT/k_map.nii.gz
OUT/lobes.nii.gz            MAP lobes: (w, kappa) x 3 (zero for absent lobes); OUT/fiso.nii.gz, OUT/s0.nii.gz
OUT/pmean/                  posterior-mean prediction and fODF (same file names)
Usage (standalone): predict_v14.py --run-dir RUN --out OUT
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_v14 import KS, k_posterior  # noqa: E402

LOBE_SL = {1: slice(0, 1), 2: slice(1, 3), 3: slice(3, 6)}


def desc_to_mrtrix_matrix(affine: np.ndarray) -> np.ndarray:
    """(45, 45) map descoteaux07 bvec-frame coefs -> tournier07 scanner-frame coefs (score_all.own_to_mrtrix)."""
    from dipy.core.sphere import Sphere
    from dipy.data import get_sphere
    from dipy.reconst.shm import sf_to_sh, sh_to_sf
    u = get_sphere(name="repulsion724").vertices
    v = bvec_to_scanner(u, affine)
    Bd = sh_to_sf(np.eye(45), Sphere(xyz=u), sh_order_max=8, basis_type="descoteaux07", legacy=False)
    return sf_to_sh(Bd, Sphere(xyz=v), sh_order_max=8, basis_type="tournier07", legacy=False)


def bvec_to_scanner(u: np.ndarray, affine: np.ndarray) -> np.ndarray:
    M3 = affine[:3, :3] / np.linalg.norm(affine[:3, :3], axis=0)
    v = u.copy()
    if np.linalg.det(affine[:3, :3]) > 0:
        v[..., 0] = -v[..., 0]
    w = v @ M3.T
    return w / np.maximum(np.linalg.norm(w, axis=-1, keepdims=True), 1e-12)


def save_vol(arr, m, affine, path, hdr=None):
    vol = np.zeros(m.shape + arr.shape[1:], np.float32)
    vol[m] = arr
    if hdr is not None:
        h = hdr.copy()
        h.set_data_dtype(np.float32)
        h["scl_slope"] = np.nan
        h["scl_inter"] = np.nan
        nib.save(nib.Nifti1Image(vol, affine, h), str(path))
    else:
        nib.save(nib.Nifti1Image(vol, affine), str(path))


@torch.no_grad()
def write_outputs(model, subj, gd, groups, Y, cfg, out: Path, batch: int = 32768) -> None:
    from train_v14 import residuals
    model.eval()
    m = subj.mask_full
    N = gd.coords.shape[0]
    nd = len(subj.diff_idx)
    pred = {k: np.zeros((N, nd), np.float32) for k in ("map", "pmean")}
    fod = {k: np.zeros((N, 45), np.float32) for k in ("map", "pmean")}
    peaks = np.zeros((N, 3, 3), np.float32)
    lob = np.zeros((N, 3, 2), np.float32)
    post_all = np.zeros((N, 3), np.float32)
    fiso = np.zeros((N, model.n_iso), np.float32)
    s0 = np.zeros(N, np.float32)
    for s in range(0, N, batch):
        idx = torch.arange(s, min(N, s + batch), device=gd.coords.device)
        e = s + len(idx)
        o = model(gd.coords[idx])
        r, _ = residuals(model, o, gd, idx, groups, Y, cfg, "train")
        post = k_posterior(r, cfg["tau_val"], cfg["alpha"])
        km = o["count_logits"].argmax(-1) if cfg.get("ksel") == "count" and o.get("count_logits") is not None else post.argmax(-1)
        ar = torch.arange(len(idx), device=km.device)
        for si, g in enumerate(groups):
            c = g["all_t"] if "all_t" in g else torch.from_numpy(g["all"]).to(gd.coords.device)
            pr = model.signal_K(o, si, Y[c]).clamp_min(0)
            pred["map"][s:e, c.cpu().numpy()] = pr[ar, km].cpu().numpy()
            pred["pmean"][s:e, c.cpu().numpy()] = (post[:, :, None] * pr).sum(1).cpu().numpy()
        fod["map"][s:e] = o["f_K"][ar, km].cpu().numpy()
        fod["pmean"][s:e] = (post[:, :, None] * o["f_K"]).sum(1).cpu().numpy()
        post_all[s:e] = post.cpu().numpy()
        fiso[s:e] = o["f_iso"][ar, km].cpu().numpy()
        s0[s:e] = o["s0"][ar, km, 0].cpu().numpy()
        u, w, kap = o["u"].cpu().numpy(), o["w"].cpu().numpy(), o["kappa"].cpu().numpy()
        kmn = km.cpu().numpy()
        for K in KS:
            sel = np.where(kmn == K - 1)[0]
            gsel = s + sel
            sl = LOBE_SL[K]
            uw, ww, kk = u[sel, sl], w[sel, sl], kap[sel, sl]
            order = np.argsort(-ww, 1)
            uw = np.take_along_axis(uw, order[..., None], 1)
            ww = np.take_along_axis(ww, order, 1)
            kk = np.take_along_axis(kk, order, 1)
            pf, ps = cfg.get("peak_min_frac", 0.0), cfg.get("peak_min_sep", 0.0)
            if (pf > 0 or ps > 0) and K > 1:
                # own-peak rule: merge a lobe into a stronger kept lobe within ps degrees, then drop lobes below
                # pf x the voxel's largest weight
                ww = ww.copy()
                cs = math.cos(math.radians(ps)) if ps > 0 else 2.0
                for j in range(1, K):
                    for i in range(j):
                        close = (np.abs((uw[:, i] * uw[:, j]).sum(-1)) >= cs) & (ww[:, i] > 0) & (ww[:, j] > 0)
                        ww[close, i] += ww[close, j]
                        ww[close, j] = 0
                ww[ww < pf * ww.max(1, keepdims=True)] = 0
                o2 = np.argsort(-ww, 1)
                ww = np.take_along_axis(ww, o2, 1)
                uw = np.take_along_axis(uw, o2[..., None], 1)
            peaks[gsel, :K] = uw * ww[..., None]
            lob[gsel, :K, 0] = ww
            lob[gsel, :K, 1] = kk
    zero = (subj.data[m][:, np.concatenate([subj.b0_idx, subj.train_idx])] == 0).all(1)
    aff, hdr = subj.img.affine, subj.img.header
    T = desc_to_mrtrix_matrix(aff).astype(np.float32)
    b0s = np.maximum(subj.b0_mean[m], 50.0)
    for kind, d in (("map", out), ("pmean", out / "pmean")):
        d.mkdir(parents=True, exist_ok=True)
        full = np.zeros(subj.data.shape, np.float32)
        full[..., subj.b0_idx] = subj.data[..., subj.b0_idx]
        full[~m] = 0
        p = pred[kind] * b0s[:, None]
        p[zero] = 0
        tmp = full[m]
        tmp[:, subj.diff_idx] = p
        full[m] = tmp
        h = hdr.copy()
        h.set_data_dtype(np.float32)
        h["scl_slope"] = np.nan
        h["scl_inter"] = np.nan
        nib.save(nib.Nifti1Image(full, aff, h), str(d / "predicted_full.nii.gz"))
        for ext in ("bval", "bvec"):
            (d / f"predicted_full.{ext}").write_text((subj.data_dir / f"dwmri.{ext}").read_text())
        save_vol(fod[kind], m, aff, d / "fod_sh.nii.gz")
        save_vol(fod[kind] @ T, m, aff, d / "wmfod.nii.gz")
    pk = bvec_to_scanner(peaks.reshape(-1, 3), aff).reshape(N, 3, 3) * np.linalg.norm(peaks, axis=-1, keepdims=True)
    save_vol(pk.reshape(N, 9), m, aff, out / "peaks.nii.gz")
    save_vol(post_all, m, aff, out / "k_posterior.nii.gz")
    save_vol((post_all.argmax(1) + 1).astype(np.float32), m, aff, out / "k_map.nii.gz")
    save_vol(lob.reshape(N, 6), m, aff, out / "lobes.nii.gz")
    save_vol(fiso, m, aff, out / "fiso.nii.gz")
    save_vol(s0, m, aff, out / "s0.nii.gz")
    (out / "fod_sh.json").write_text(json.dumps({
        "basis": "dipy descoteaux07 legacy=False, sh_order_max 8, 45 coefs, gradient-table (bvec) frame; wmfod.nii.gz = "
                 "MRtrix tournier07 scanner frame", "units": "fODF integral = WM signal fraction",
        "k": "MAP K from p(K | training residuals), tau %.3e alpha %g" % (cfg["tau_val"], cfg["alpha"]),
        "fod_min_over_sphere_note": "truncated Watson lobes can ring slightly negative at high kappa"}, indent=1))
    model.train()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--alpha", type=float, default=None, help="override the posterior's alpha (post hoc)")
    ap.add_argument("--ksel", default=None, choices=["posterior", "count"], help="K selection at prediction time")
    ap.add_argument("--peak-min-frac", type=float, default=0.0, help="own lobe peaks: drop lobes below this x voxel max w")
    ap.add_argument("--peak-min-sep", type=float, default=0.0, help="own lobe peaks: merge lobes closer than this (deg)")
    a = ap.parse_args()
    from data_v11 import load_subject, shell_groups
    from model_v11 import sh_basis
    from model_v14 import OrientationField
    from train_v14 import GPUData
    dev = torch.device("cuda")
    ck = torch.load(a.run_dir / "checkpoints" / "last.pt", map_location=dev, weights_only=False)
    cfg = ck["cfg"]
    if a.alpha is not None:
        cfg["alpha"] = a.alpha
    cfg["peak_min_frac"], cfg["peak_min_sep"] = a.peak_min_frac, a.peak_min_sep
    if a.ksel is not None:
        cfg["ksel"] = a.ksel
    subj = load_subject(ck["data_dir"], cfg["split_tag"], "mask_full", cfg["split_dir"] or None)
    groups = shell_groups(subj)
    model = OrientationField(cfg, np.asarray(ck["R_init"]), ck["shell_q"], ck["b_max"],
                             None if ck["iso_table"] is None else np.asarray(ck["iso_table"])).to(dev)
    model.load_state_dict(ck["model"])
    gd = GPUData(subj, dev, None)
    Y = torch.from_numpy(sh_basis(subj.bvecs[subj.diff_idx], 8)[0]).to(dev)
    for g in groups:
        for k in ("train", "val", "test", "all"):
            g[k + "_t"] = torch.from_numpy(g[k]).to(dev)
    write_outputs(model, subj, gd, groups, Y, cfg, a.out)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
