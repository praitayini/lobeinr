"""[hcp_topup copy (via lobeinr_real_prequal) of prequal_v14/build_ref_v14.py: only the data root changed.]
Reference fODFs, DTI and per-shell SH signal fits from the PreQual'd, aligned dir96+dir97 reference.

Stages (skipped when outputs exist): msmt dti rumba shfit halves
  msmt    dwi2response dhollander + dwi2fod msmt_csd (lmax 8,0,0), sh2peaks -num 3           -> ref/fod/
  dti     dwi2tensor on b0 + b1000: fa, md, v1; wm_mask_fa02 = FA > 0.2 within the mask     -> ref/dti/, ref/
  rumba   RUMBA-SD (eval_v11/build_refs.rumba_global_torch, same settings as eval_v11)     -> ref/rumba/
  shfit   amp2sh -lmax 8 per shell (b0 mean kept separately): noise-reduced reference signal at any direction
  halves  dir96-only and dir97-only MSMT with the full-ref responses; ACC floor vs each other and vs the full ref
Mask: the std split's input brain mask (data_v14/<S>/ref/mask_input_std.nii.gz).  Usage: build_ref_v14.py <id> [stages]
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import nibabel as nib
import numpy as np

ROOT = Path(os.environ["ANGULAR_SR"])
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared/eval_v11"))
NT = os.environ.get("THREADS", "8")
# MRtrix python scripts (dwi2response) start with `#!/usr/bin/env python`
ENV = dict(os.environ, PATH=os.environ["MRTRIX_BIN"] + ":" + os.environ["TORCH_ENV"] + "/bin:" + os.environ["PATH"])


def sh(cmd):
    subprocess.run([str(c) for c in cmd], check=True, env=ENV)


def acc(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = a[:, 1:45], b[:, 1:45]
    return (a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-12)


def load(p: Path) -> np.ndarray:
    return np.asarray(nib.load(str(p)).dataobj, dtype=np.float32)


class Ref:
    def __init__(self, sid: str):
        self.S = f"hcp_sub{sid}"
        self.R = Path(os.environ["DATA_ROOT"]) / "data_v14" / self.S / "ref"  # hcp_topup
        self.mask = self.R / "mask_input_std.nii.gz"
        self.dwi, self.bvec, self.bval = self.R / "dwi.nii.gz", self.R / "dwi.bvec", self.R / "dwi.bval"
        self.n96 = json.loads((self.R / "work" / "prenorm.json").read_text())["n96"]

    def mif(self, td: Path, coord: str | None = None) -> Path:
        out = td / f"dwi{'_' + coord.replace(':', '-') if coord else ''}.mif"
        cmd = ["mrconvert", self.dwi, out, "-fslgrad", self.bvec, self.bval, "-quiet", "-force"]
        if coord:
            cmd += ["-coord", "3", coord]
        sh(cmd)
        return out


def stage_msmt(r: Ref):
    od = r.R / "fod"
    od.mkdir(exist_ok=True)
    if (od / "peaks.nii.gz").exists():
        return
    with tempfile.TemporaryDirectory(dir=od) as td:
        m = r.mif(Path(td))
        sh(["dwi2response", "dhollander", m, od / "wm.txt", od / "gm.txt", od / "csf.txt", "-mask", r.mask,
            "-voxels", od / "response_voxels.nii.gz", "-quiet", "-force", "-nthreads", NT])
        sh(["dwi2fod", "msmt_csd", m, od / "wm.txt", od / "wmfod.nii.gz", od / "gm.txt", od / "gm.nii.gz",
            od / "csf.txt", od / "csf.nii.gz", "-lmax", "8,0,0", "-mask", r.mask, "-quiet", "-force", "-nthreads", NT])
    sh(["sh2peaks", od / "wmfod.nii.gz", od / "peaks.nii.gz", "-num", "3", "-mask", r.mask, "-quiet", "-force",
        "-nthreads", NT])


def stage_dti(r: Ref):
    od = r.R / "dti"
    od.mkdir(exist_ok=True)
    if not (od / "fa.nii.gz").exists():
        with tempfile.TemporaryDirectory(dir=od) as td:
            td = Path(td)
            sh(["dwiextract", r.mif(td), td / "b.mif", "-shells", "0,1000", "-quiet", "-force"])
            sh(["dwi2tensor", td / "b.mif", td / "dt.mif", "-mask", r.mask, "-quiet", "-force", "-nthreads", NT])
            sh(["tensor2metric", td / "dt.mif", "-fa", od / "fa.nii.gz", "-adc", od / "md.nii.gz", "-vector",
                od / "v1.nii.gz", "-modulate", "none", "-mask", r.mask, "-quiet", "-force"])
    img = nib.load(str(r.mask))
    wm = (np.nan_to_num(load(od / "fa.nii.gz")) > 0.2) & (img.get_fdata() > 0)
    nib.save(nib.Nifti1Image(wm.astype(np.uint8), img.affine), str(r.R / "wm_mask_fa02.nii.gz"))


def stage_rumba(r: Ref, n_iter: int = 600, chunk: int = 40000):
    from build_refs import rumba_global_torch
    from dipy.core.gradients import gradient_table
    from dipy.data import get_sphere
    from dipy.reconst.dti import TensorModel
    from dipy.reconst.rumba import RumbaSDModel
    from dipy.reconst.shm import sf_to_sh

    od = r.R / "rumba"
    od.mkdir(exist_ok=True)
    if (od / "rumba_fod.nii.gz").exists():
        return
    t0 = time.time()
    g = np.loadtxt(r.R / "dwi.b")  # MRtrix scanner-frame table (rotated) -> SH in MRtrix's frame
    bvals = np.where(g[:, 3] < 50, 0, np.round(g[:, 3] / 1000) * 1000)
    dirs = g[:, :3].copy()
    dirs[bvals == 0] = 0
    gtab = gradient_table(bvals, bvecs=dirs, b0_threshold=50)
    img = nib.load(str(r.dwi))
    data = load(r.dwi)
    mask = nib.load(str(r.mask)).get_fdata() > 0
    fa = np.nan_to_num(load(r.R / "dti" / "fa.nii.gz"))
    sf = mask & (fa > 0.7)
    evals = []
    for s in (1000, 2000, 3000):
        sel = (bvals == 0) | (bvals == s)
        ev = TensorModel(gradient_table(bvals[sel], bvecs=dirs[sel], b0_threshold=50), fit_method="WLS").fit(
            data[sf][:, sel]).evals.mean(0)
        evals.append([ev[0], (ev[1] + ev[2]) / 2, (ev[1] + ev[2]) / 2])
    evals = np.array(evals)
    sphere = get_sphere(name="repulsion724")
    model = RumbaSDModel(gtab, wm_response=evals, gm_response=0.8e-3, csf_response=3.0e-3, n_iter=n_iter,
                         recon_type="smf", n_coils=1, R=1, voxelwise=False, use_tv=False, sphere=sphere)
    idx = np.argwhere(mask)
    nv = sphere.vertices.shape[0]
    fod_sf = np.zeros((len(idx), nv), np.float32)
    iso = np.zeros((len(idx), 2), np.float32)
    for k in range(0, len(idx), chunk):
        sl = idx[k:k + chunk]
        p = rumba_global_torch(model, data[sl[:, 0], sl[:, 1], sl[:, 2]])
        fod_sf[k:k + chunk], iso[k:k + chunk] = p[:, :nv], p[:, nv:nv + 2]
        print(f"rumba {r.S} {k + len(sl)}/{len(idx)} {time.time() - t0:.0f}s", flush=True)
    shc = sf_to_sh(fod_sf, sphere, sh_order_max=8, basis_type="tournier07", legacy=False).astype(np.float32)
    vol = np.zeros(mask.shape + (45,), np.float32)
    vol[idx[:, 0], idx[:, 1], idx[:, 2]] = shc
    nib.save(nib.Nifti1Image(vol, img.affine), str(od / "rumba_fod.nii.gz"))
    for j, n in enumerate(("gm", "csf")):
        v = np.zeros(mask.shape, np.float32)
        v[idx[:, 0], idx[:, 1], idx[:, 2]] = iso[:, j]
        nib.save(nib.Nifti1Image(v, img.affine), str(od / f"rumba_{n}_fraction.nii.gz"))
    sh(["sh2peaks", od / "rumba_fod.nii.gz", od / "rumba_peaks.nii.gz", "-num", "3", "-mask", r.mask, "-quiet",
        "-force", "-nthreads", NT])
    info = {"wm_response_evals_per_shell": evals.tolist(), "n_sf_voxels": int(sf.sum()), "n_iter": n_iter,
            "settings": "as eval_v11 (smf Rician, global, no TV, repulsion724, gm 0.8e-3, csf 3e-3)",
            "seconds": time.time() - t0}
    (od / "rumba_info.json").write_text(json.dumps(info, indent=2))


def stage_shfit(r: Ref):
    od = r.R / "shfit"
    od.mkdir(exist_ok=True)
    if (od / "sh_b3000.nii.gz").exists():
        return
    with tempfile.TemporaryDirectory(dir=od) as td:
        m = r.mif(Path(td))
        for s in (1000, 2000, 3000):
            sh(["amp2sh", m, od / f"sh_b{s}.nii.gz", "-shells", str(s), "-lmax", "8", "-quiet", "-force",
                "-nthreads", NT])
    sh(["cp", r.R / "b0_mean.nii.gz", od / "b0_mean.nii.gz"])


def stage_halves(r: Ref):
    od = r.R / "halves"
    od.mkdir(exist_ok=True)
    n = len(np.loadtxt(r.bval))
    fd = r.R / "fod"
    with tempfile.TemporaryDirectory(dir=od) as td:
        for tag, c in (("dir96", f"0:{r.n96 - 1}"), ("dir97", f"{r.n96}:{n - 1}")):
            if (od / f"wmfod_{tag}.nii.gz").exists():
                continue
            m = r.mif(Path(td), c)
            sh(["dwi2fod", "msmt_csd", m, fd / "wm.txt", od / f"wmfod_{tag}.nii.gz", fd / "gm.txt", Path(td) / "g.mif",
                fd / "csf.txt", Path(td) / "c.mif", "-lmax", "8,0,0", "-mask", r.mask, "-quiet", "-force",
                "-nthreads", NT])


def qc(r: Ref):
    wm = nib.load(str(r.R / "wm_mask_fa02.nii.gz")).get_fdata() > 0
    full = load(r.R / "fod" / "wmfod.nii.gz")[wm]
    out = {"n_wm": int(wm.sum())}
    h = {t: load(r.R / "halves" / f"wmfod_{t}.nii.gz")[wm] for t in ("dir96", "dir97")
         if (r.R / "halves" / f"wmfod_{t}.nii.gz").exists()}
    if len(h) == 2:
        out["acc_dir96_vs_dir97"] = float(np.mean(acc(h["dir96"], h["dir97"])))
        out["acc_dir96_vs_full"] = float(np.mean(acc(h["dir96"], full)))
        out["acc_dir97_vs_full"] = float(np.mean(acc(h["dir97"], full)))
    rp = r.R / "rumba" / "rumba_fod.nii.gz"
    if rp.exists():
        out["acc_rumba_vs_msmt"] = float(np.mean(acc(load(rp)[wm], full)))
        pa = np.nan_to_num(load(r.R / "fod" / "peaks.nii.gz")[wm][:, :3])
        pb = np.nan_to_num(load(r.R / "rumba" / "rumba_peaks.nii.gz")[wm][:, :3])
        na, nb = np.linalg.norm(pa, axis=1), np.linalg.norm(pb, axis=1)
        ok = (na > 0) & (nb > 0)
        ang = np.degrees(np.arccos(np.clip(np.abs((pa[ok] * pb[ok]).sum(1)) / (na[ok] * nb[ok]), 0, 1)))
        out["rumba_vs_msmt_main_peak_median_deg"] = float(np.median(ang))
    (r.R / "ref_qc.json").write_text(json.dumps(out, indent=1))
    print(r.S, "ref QC", out, flush=True)


if __name__ == "__main__":
    ref = Ref(sys.argv[1])
    stages = sys.argv[2:] or ["msmt", "dti", "shfit", "halves", "rumba", "qc"]
    for st in stages:
        print(f"[{time.strftime('%F %T')}] {ref.S} stage {st}", flush=True)
        {"msmt": stage_msmt, "dti": stage_dti, "rumba": stage_rumba, "shfit": stage_shfit, "halves": stage_halves,
         "qc": qc}[st](ref)
