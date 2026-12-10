"""Reference fODFs / DTI from the aligned independent ref data (dir96_LR + dir97_LR, 193 volumes, dir95_LR _nd space).

Stages (each skipped if its outputs exist):
  msmt   dwi2response dhollander + dwi2fod msmt_csd (WM lmax 8, GM/CSF lmax 0), sh2peaks -num 3, plus a b0+b1000
         `dwi2response tournier` response for single-shell refits                              -> <out>/
  dti    dwi2tensor on b0 + b1000: FA, MD, V1; FA/V1 agreement with dir95 _nd b0+b1000 DTI (alignment/bvec check)
  rumba  DIPY RUMBA-SD (Rician: recon_type='smf', n_coils=1, global fit without TV), repulsion724, per-shell tensor WM
         kernel; fODF projected to MRtrix tournier07 SH lmax 8 in the scanner frame          -> <out>/rumba/
         Default backend: an exact torch/CUDA port of DIPY's global iteration (check with --test N --backend torch)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import nibabel as nib
import numpy as np

ROOT = Path(os.environ["ANGULAR_SR"])
NT = os.environ.get("THREADS", "8")
ENV = dict(os.environ, PATH=os.environ["MRTRIX_BIN"] + ":" + os.environ["PATH"])


def sh(cmd):
    subprocess.run([str(c) for c in cmd], check=True, env=ENV)


def paths(sid: str):
    S = f"hcp_sub{sid}"
    P = ROOT / "data" / f"{S}_ref" / "preprocessed"
    out = ROOT / "results_v11" / "hq_ref_indep" / S
    hq = ROOT / "results_v8" / ("hq_reference" if S == "hcp_sub100610" else f"hq_reference_{S}")
    return S, P, out, hq


def stage_msmt(sid: str):
    S, P, out, hq = paths(sid)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "peaks.nii.gz").exists() and (out / "response_b1000.txt").exists():
        return
    shutil.copy(P / "mask_full.nii.gz", out / "mask_full.nii.gz")
    shutil.copy(hq / "wm_mask_fa02.nii.gz", out / "wm_mask_fa02.nii.gz")
    mask = out / "mask_full.nii.gz"
    with tempfile.TemporaryDirectory(dir=out) as td:
        td = Path(td)
        mif = td / "dwi.mif"
        sh(["mrconvert", P / "dwmri.nii.gz", mif, "-fslgrad", P / "dwmri.bvec", P / "dwmri.bval", "-quiet", "-force"])
        sh(["dwi2response", "dhollander", mif, out / "wm.txt", out / "gm.txt", out / "csf.txt", "-mask", mask,
            "-voxels", out / "response_voxels.nii.gz", "-quiet", "-force", "-nthreads", NT])
        sh(["dwi2fod", "msmt_csd", mif, out / "wm.txt", out / "wmfod.mif", out / "gm.txt", out / "gm.mif",
            out / "csf.txt", out / "csf.mif", "-lmax", "8,0,0", "-mask", mask, "-quiet", "-force", "-nthreads", NT])
        for k in ("wmfod", "gm", "csf"):
            sh(["mrconvert", out / f"{k}.mif", out / f"{k}.nii.gz", "-quiet", "-force"])
        sh(["dwiextract", mif, td / "b1000.mif", "-shells", "0,1000", "-quiet", "-force"])
        sh(["dwi2response", "tournier", td / "b1000.mif", out / "response_b1000.txt", "-mask", mask,
            "-quiet", "-force", "-nthreads", NT])
    sh(["sh2peaks", out / "wmfod.nii.gz", out / "peaks.nii.gz", "-num", "3", "-mask", mask, "-quiet", "-force",
        "-nthreads", NT])


def dti_b1000(dwi: Path, bvec: Path, bval: Path, mask: Path, od: Path, prefix: str):
    with tempfile.TemporaryDirectory(dir=od) as td:
        td = Path(td)
        sh(["mrconvert", dwi, td / "a.mif", "-fslgrad", bvec, bval, "-quiet", "-force"])
        sh(["dwiextract", td / "a.mif", td / "b.mif", "-shells", "0,1000", "-quiet", "-force"])
        sh(["dwi2tensor", td / "b.mif", td / "dt.mif", "-mask", mask, "-quiet", "-force", "-nthreads", NT])
        sh(["tensor2metric", td / "dt.mif", "-fa", od / f"{prefix}fa.nii.gz", "-adc", od / f"{prefix}md.nii.gz",
            "-vector", od / f"{prefix}v1.nii.gz", "-modulate", "none", "-mask", mask, "-quiet", "-force"])


def stage_dti(sid: str):
    S, P, out, hq = paths(sid)
    od = out / "dti"
    od.mkdir(parents=True, exist_ok=True)
    mask = P / "mask_full.nii.gz"
    if not (od / "fa.nii.gz").exists():
        dti_b1000(P / "dwmri.nii.gz", P / "dwmri.bvec", P / "dwmri.bval", mask, od, "")
    qc = out / "qc"
    qc.mkdir(exist_ok=True)
    nd = ROOT / "data" / f"{S}_nd" / "preprocessed"
    if not (qc / "dir95_nd_b1000_fa.nii.gz").exists():
        dti_b1000(nd / "dwmri.nii.gz", nd / "dwmri.bvec", nd / "dwmri.bval", mask, qc, "dir95_nd_b1000_")
    # cross-run noise floor for the agreement numbers: dir96-only vs dir97-only DTI of the aligned ref
    n96 = len(np.loadtxt(ROOT / "data" / f"{S}_ref" / "raw" / f"{sid}_3T_DWI_dir96_LR.bval"))
    nall = len(np.loadtxt(P / "dwmri.bval"))
    for tag, rng_ in (("dir96", f"0:{n96 - 1}"), ("dir97", f"{n96}:{nall - 1}")):
        if not (qc / f"ref_{tag}_b1000_fa.nii.gz").exists():
            with tempfile.TemporaryDirectory(dir=qc) as td:
                td = Path(td)
                sh(["mrconvert", P / "dwmri.nii.gz", td / "a.mif", "-fslgrad", P / "dwmri.bvec", P / "dwmri.bval",
                    "-coord", "3", rng_, "-quiet", "-force"])
                sh(["mrconvert", td / "a.mif", td / "a.nii", "-export_grad_fsl", td / "a.bvec", td / "a.bval", "-quiet"])
                dti_b1000(td / "a.nii", td / "a.bvec", td / "a.bval", mask, qc, f"ref_{tag}_b1000_")
    fa_r = nib.load(str(od / "fa.nii.gz")).get_fdata()
    fa_i = nib.load(str(qc / "dir95_nd_b1000_fa.nii.gz")).get_fdata()
    v_r = nib.load(str(od / "v1.nii.gz")).get_fdata()
    v_i = nib.load(str(qc / "dir95_nd_b1000_v1.nii.gz")).get_fdata()
    m = nib.load(str(mask)).get_fdata() > 0
    wm = nib.load(str(out / "wm_mask_fa02.nii.gz")).get_fdata() > 0 if (out / "wm_mask_fa02.nii.gz").exists() else m
    nib.save(nib.Nifti1Image(((fa_r > 0.2) & m).astype(np.uint8), nib.load(str(mask)).affine),
             str(out / "wm_mask_fa02_ref.nii.gz"))
    fa_r, fa_i, v_r, v_i = (np.nan_to_num(x) for x in (fa_r, fa_i, v_r, v_i))
    hi = m & (fa_r > 0.4) & (fa_i > 0.4)
    ang = np.degrees(np.arccos(np.clip(np.abs((v_r[hi] * v_i[hi]).sum(-1)), 0, 1)))
    ld = lambda p: np.nan_to_num(nib.load(str(p)).get_fdata())  # noqa: E731
    fa_a, fa_b = ld(qc / "ref_dir96_b1000_fa.nii.gz"), ld(qc / "ref_dir97_b1000_fa.nii.gz")
    v_a, v_b = ld(qc / "ref_dir96_b1000_v1.nii.gz"), ld(qc / "ref_dir97_b1000_v1.nii.gz")
    pair = {}
    sel = wm & (fa_r > 0.4) & (fa_i > 0.4) & (fa_a > 0.4) & (fa_b > 0.4)
    for nm, (x, y) in {"ref_vs_dir95": (v_r, v_i), "dir96_vs_dir97": (v_a, v_b), "dir96_vs_dir95": (v_a, v_i),
                       "dir97_vs_dir95": (v_b, v_i)}.items():
        g = np.degrees(np.arccos(np.clip(np.abs((x[sel] * y[sel]).sum(-1)), 0, 1)))
        pair[nm] = {"median_deg": float(np.median(g)), "p75_deg": float(np.percentile(g, 75))}
    pair["fa_corr_wm"] = {"dir96_vs_dir97": float(np.corrcoef(fa_a[wm], fa_b[wm])[0, 1]),
                          "dir96_vs_dir95": float(np.corrcoef(fa_a[wm], fa_i[wm])[0, 1]),
                          "dir97_vs_dir95": float(np.corrcoef(fa_b[wm], fa_i[wm])[0, 1])}
    res = {"fa_corr_brain": float(np.corrcoef(fa_r[m], fa_i[m])[0, 1]),
           "fa_corr_wm": float(np.corrcoef(fa_r[wm], fa_i[wm])[0, 1]),
           "v1_angle_deg_fa04_median": float(np.median(ang)), "v1_angle_deg_fa04_p90": float(np.percentile(ang, 90)),
           "n_fa04": int(hi.sum()), "dice_fa02": float(2 * ((fa_r > 0.2) & (fa_i > 0.2) & m).sum()
                                                         / (((fa_r > 0.2) & m).sum() + ((fa_i > 0.2) & m).sum())),
           "single_run_v1_agreement_wm_all4_fa04": {"n": int(sel.sum()), **pair}}
    (qc / "dti_agreement.json").write_text(json.dumps(res, indent=2))
    print(S, "ref vs dir95 b1000 DTI:", res, flush=True)


def rumba_global_torch(model, x: np.ndarray) -> np.ndarray:
    """Port of dipy.reconst.rumba.rumba_deconv_global (use_tv=False) to torch/CUDA, float32 as in DIPY.

    Same data preparation as RumbaSDModel._global_fit (b0 normalization, b0-first reordering, clip at 1), same
    initialisation, Perron continued-fraction Bessel ratio, per-voxel sigma^2 update and clamps, and final
    normalisation. Returns (n_vox, n_comp) volume fractions.
    """
    import torch
    from dipy.reconst.rumba import _EPS, generate_kernel
    from dipy.reconst.shm import normalize_data

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    d = normalize_data(x.astype(np.float64), model.where_b0s, min_signal=_EPS)
    d = np.concatenate((np.ones((len(d), 1)), d[:, model.where_dwi]), axis=1)
    d[d > 1] = 1
    kernel = generate_kernel(model.gtab, model.sphere, model.wm_response, model.gm_response,
                             model.csf_response).astype(np.float32)
    K = torch.from_numpy(kernel).to(dev)
    D = torch.from_numpy(d.astype(np.float32).T).to(dev).contiguous()  # (n_grad, n_vox)
    n_grad, n_comp = K.shape
    n = 1  # Rician (smf)

    def ratio(z):
        return z / ((2 * n + z) - (2 * z * (n + 0.5) / (2 * n + 1 + 2 * z - (2 * z * (n + 1.5) / (
            2 * n + 2 + 2 * z - (2 * z * (n + 2.5) / (2 * n + 3 + 2 * z)))))))

    f = torch.full((n_comp, D.shape[1]), 1.0 / n_comp, device=dev)
    rb = K @ f
    s2 = torch.full_like(D, (1 / 15) ** 2)
    rbs = D * rb / s2
    Kt = K.T.contiguous()
    for _ in range(model.n_iter):
        r = ratio(rbs)
        f = torch.clamp(f * ((Kt @ (D * r)) / (Kt @ rb + _EPS)), min=0)
        rb = K @ f
        rbs = D * rb / s2
        s2i = (1 / (n_grad * n)) * torch.sum((D ** 2 + rb ** 2) / 2 - (s2 * rbs) * r, dim=0)
        s2i = torch.clamp(s2i, min=(1 / 80) ** 2, max=(1 / 8) ** 2)
        s2 = s2i[None, :].expand_as(D)
    f = f.double()
    f = f / (f.sum(0, keepdim=True) + _EPS)
    return f.T.cpu().numpy()


def stage_rumba(sid: str, chunk: int, n_iter: int, test: int = 0, backend: str = "torch"):
    from dipy.core.gradients import gradient_table
    from dipy.data import get_sphere
    from dipy.reconst.dti import TensorModel
    from dipy.reconst.rumba import RumbaSDModel
    from dipy.reconst.shm import sf_to_sh

    S, P, out, hq = paths(sid)
    od = out / "rumba"
    od.mkdir(parents=True, exist_ok=True)
    if (od / "rumba_fod.nii.gz").exists() and not test:
        return
    t0 = time.time()
    g = np.loadtxt(P / "dwmri.b")  # MRtrix scanner-frame table (rotated), so DIPY directions == MRtrix frame
    bvals = np.where(g[:, 3] < 50, 0, np.round(g[:, 3] / 1000) * 1000)
    dirs = g[:, :3].copy()
    dirs[bvals == 0] = 0
    gtab = gradient_table(bvals, bvecs=dirs, b0_threshold=50)
    img = nib.load(str(P / "dwmri.nii.gz"))
    data = np.asarray(img.dataobj, dtype=np.float32)
    mask = nib.load(str(P / "mask_full.nii.gz")).get_fdata() > 0
    fa = nib.load(str(out / "dti" / "fa.nii.gz")).get_fdata()
    sf = mask & (fa > 0.7)
    evals = []
    for s in (1000, 2000, 3000):
        sel = (bvals == 0) | (bvals == s)
        gs = gradient_table(bvals[sel], bvecs=dirs[sel], b0_threshold=50)
        ev = TensorModel(gs, fit_method="WLS").fit(data[sf][:, sel]).evals
        lam = ev.mean(0)
        evals.append([lam[0], (lam[1] + lam[2]) / 2, (lam[1] + lam[2]) / 2])
    evals = np.array(evals)
    sphere = get_sphere(name="repulsion724")
    model = RumbaSDModel(gtab, wm_response=evals, gm_response=0.8e-3, csf_response=3.0e-3, n_iter=n_iter,
                         recon_type="smf", n_coils=1, R=1, voxelwise=False, use_tv=False, sphere=sphere)
    idx = np.argwhere(mask)
    if test:
        rng = np.random.default_rng(0)
        idx = idx[rng.choice(len(idx), test, replace=False)]
    nv = sphere.vertices.shape[0]
    fod_sf = np.zeros((len(idx), nv), np.float32)
    iso = np.zeros((len(idx), 2), np.float32)
    for k in range(0, len(idx), chunk):
        sl = idx[k:k + chunk]
        x = data[sl[:, 0], sl[:, 1], sl[:, 2]]
        if backend == "torch":
            params = rumba_global_torch(model, x)
        else:
            fit = model.fit(x[:, None, None, :], mask=np.ones((len(sl), 1, 1), bool))
            params = np.asarray(fit.model_params).reshape(len(sl), -1)
        fod_sf[k:k + chunk] = params[:, :nv]
        iso[k:k + chunk] = params[:, nv:nv + 2]
        print(f"rumba[{backend}] {S} {k + len(sl)}/{len(idx)} voxels, {time.time() - t0:.0f}s", flush=True)
    if test and backend == "torch":
        # exactness check against DIPY's own global fit on the first 2000 test voxels
        x = data[idx[:2000, 0], idx[:2000, 1], idx[:2000, 2]]
        ref = np.asarray(model.fit(x[:, None, None, :], mask=np.ones((len(x), 1, 1), bool)).model_params).reshape(len(x), -1)
        tor = np.concatenate([fod_sf[:2000], iso[:2000]], 1)
        shd = sf_to_sh(ref[:, :nv], sphere, sh_order_max=8, basis_type="tournier07", legacy=False)
        sht = sf_to_sh(tor[:, :nv], sphere, sh_order_max=8, basis_type="tournier07", legacy=False)
        acc = (shd[:, 1:] * sht[:, 1:]).sum(1) / np.maximum(np.linalg.norm(shd[:, 1:], axis=1) * np.linalg.norm(sht[:, 1:], axis=1), 1e-12)
        print(f"torch vs dipy (2000 vox): max|param diff| {np.abs(ref - tor[:, :ref.shape[1]]).max():.2e}, "
              f"SH ACC min {acc.min():.6f} mean {acc.mean():.6f}, iso max diff {np.abs(ref[:, nv:] - tor[:, nv:]).max():.2e}",
              flush=True)
    shc = sf_to_sh(fod_sf, sphere, sh_order_max=8, basis_type="tournier07", legacy=False).astype(np.float32)
    info = {"wm_response_evals_per_shell(b1000,b2000,b3000)": evals.tolist(), "n_sf_voxels": int(sf.sum()),
            "gm_md": 0.8e-3, "csf_md": 3.0e-3, "n_iter": n_iter, "sphere": "repulsion724", "recon_type": "smf (Rician)",
            "n_vox": int(len(idx)), "seconds": time.time() - t0, "backend": backend}
    if test:
        info["test"] = True
        print(json.dumps(info, indent=1))
        return
    vol = np.zeros(mask.shape + (45,), np.float32)
    vol[idx[:, 0], idx[:, 1], idx[:, 2]] = shc
    nib.save(nib.Nifti1Image(vol, img.affine), str(od / "rumba_fod.nii.gz"))
    for j, n in enumerate(("gm", "csf")):
        v = np.zeros(mask.shape, np.float32)
        v[idx[:, 0], idx[:, 1], idx[:, 2]] = iso[:, j]
        nib.save(nib.Nifti1Image(v, img.affine), str(od / f"rumba_{n}_fraction.nii.gz"))
    sh(["sh2peaks", od / "rumba_fod.nii.gz", od / "rumba_peaks.nii.gz", "-num", "3", "-mask", P / "mask_full.nii.gz",
        "-quiet", "-force", "-nthreads", NT])
    (od / "rumba_info.json").write_text(json.dumps(info, indent=2))
    print("rumba done", info, flush=True)
    rumba_vs_msmt(sid)


def rumba_vs_msmt(sid: str):
    """Frame/basis sanity check: RUMBA (DIPY -> tournier07) vs MRtrix MSMT-CSD on the same data, WM mask."""
    S, P, out, hq = paths(sid)
    wm = nib.load(str(out / "wm_mask_fa02.nii.gz")).get_fdata() > 0
    a = np.asarray(nib.load(str(out / "wmfod.nii.gz")).dataobj, dtype=np.float32)[wm][:, 1:45]
    b = np.asarray(nib.load(str(out / "rumba" / "rumba_fod.nii.gz")).dataobj, dtype=np.float32)[wm][:, 1:45]
    acc = (a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-12)
    pa = np.nan_to_num(np.asarray(nib.load(str(out / "peaks.nii.gz")).dataobj, dtype=np.float32)[wm][:, :3])
    pb = np.nan_to_num(np.asarray(nib.load(str(out / "rumba" / "rumba_peaks.nii.gz")).dataobj, dtype=np.float32)[wm][:, :3])
    na, nb = np.linalg.norm(pa, axis=1), np.linalg.norm(pb, axis=1)
    ok = (na > 0) & (nb > 0)
    ang = np.degrees(np.arccos(np.clip(np.abs((pa[ok] * pb[ok]).sum(1)) / (na[ok] * nb[ok]), 0, 1)))
    res = {"acc_mean": float(np.nanmean(acc)), "main_peak_angle_median_deg": float(np.median(ang)),
           "main_peak_angle_frac_lt10": float((ang < 10).mean())}
    (out / "qc").mkdir(exist_ok=True)
    (out / "qc" / "rumba_vs_msmt.json").write_text(json.dumps(res, indent=2))
    print(S, "RUMBA vs MSMT:", res, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("sid")
    ap.add_argument("--stages", nargs="+", default=["msmt", "dti", "rumba"])
    ap.add_argument("--chunk", type=int, default=40000)
    ap.add_argument("--n-iter", type=int, default=600)
    ap.add_argument("--test", type=int, default=0, help="RUMBA timing test on N random brain voxels (no output)")
    ap.add_argument("--backend", choices=["torch", "dipy"], default="torch")
    a = ap.parse_args()
    for st in a.stages:
        if st == "msmt":
            stage_msmt(a.sid)
        elif st == "dti":
            stage_dti(a.sid)
        elif st == "rumba":
            stage_rumba(a.sid, a.chunk, a.n_iter, a.test, a.backend)
        elif st == "rumba_qc":
            rumba_vs_msmt(a.sid)
