"""Unified real-data scorer for diffusion-MRI angular super-resolution (eval v14).

Derived from experiments/eval_v12/score_all.py: same signal metrics, same fODF metrics and peak rules, same fixed
25% WM sample, same leak-free responses, same per-voxel arrays for the block bootstrap (summarize_v14.py). New here:
parameterized input layout / reference, noise-free PSNR against the reference's per-shell SH fit, per-shell PSNR
(already in v12), a corpus-callosum fiber-count sanity check, and an optional method-provided peaks image.

Usage
  score_v14.py --subject S --tag T [--layout v12|v14] [--data-dir DIR] [--ref-dir DIR] [--ref-dwi-dir DIR]
               [--ref-sh FILE] [--wm-mask FILE] [--mask FILE] [--out-root DIR]
               [--method NAME=DIR ...] [--own NAME=PATH[:descoteaux07|tournier07]] [--p0]
               [--variants own,refit,dc] [--no-signal] [--no-fodf] [--no-nf] [--force]

Input layouts (all indices refer to the raw acquisition order of the input run, dir95_LR):
  v12  DIR = data/<S>/preprocessed: dwmri.{nii.gz,bval,bvec}, mask_full.nii.gz, {train,val,test}_indices_<T>.txt,
       sigma11_<T>.nii.gz. Every volume is measured.
  v14  DIR = data_v14/<S>/input/<T>: dwi.{nii.gz,bval,bvec} (b0+train+val only, eddy-rotated bvecs), test_dwi.{nii.gz,
       bval,bvec} (test volumes, sorted test order), {input,train,val,test}_indices.txt, mask.nii.gz, sigma.nii.gz.
       The scorer assembles a raw-order measured array <out-root>/common/<S>/<T>/measured_full.{nii.gz,bval,bvec};
       excluded volumes are zero and never used.
Method DIR: predicted_full.nii.gz (raw order, same grid; v14 also accepts predicted_test.nii.gz = test volumes in
  sorted test order), optional own fODF fod_sh.nii.gz (DIPY descoteaux07 legacy=False, bvec frame) or wmfod.nii.gz /
  fod.nii.gz (MRtrix tournier07, scanner frame), optional peaks.nii.gz (9 channels, MRtrix sh2peaks layout).
Reference dir (--ref-dir, default results_v11/hq_ref_indep/<id>): wmfod.nii.gz (tournier07 lmax 8), peaks.nii.gz
  (sh2peaks -num 3), wm_mask_fa02_ref.nii.gz (or --wm-mask), optional rumba/rumba_fod.nii.gz.
Reference DWI (--ref-dwi-dir, default data/hcp_sub<id>_ref/preprocessed): dwmri.{nii.gz,bval,bvec} on the input grid,
  bvecs in FSL convention for that grid (same frame as the input bvecs).

Signal (test directions, brain mask; A = S / max(mean input b0, 50), not clipped above, floored at 0):
  psnr, per-shell psnr     raw test PSNR (peak 1) vs the measured test volumes (unclipped); psnr_clip legacy.
  nll, nll_cal             Rician NLL as v12 (nll_cal uses the v11 per-shell sigma factors; only valid for sigma11).
  nf_psnr, per-shell       NOISE-FREE PSNR: prediction vs the reference's denoised signal at each test direction.
                           Reference denoised signal = per-shell real-SH fit (order 8, DIPY descoteaux07 legacy=False,
                           Laplace-Beltrami lambda 0.006) of the reference attenuation S_ref / max(mean ref b0, 50),
                           evaluated at the input's test bvecs (same grid, same FSL frame). --ref-sh overrides the fit.
                           nf_measured_psnr: the measured test volumes against the same target (noise level of the
                           input; a method above it is closer to the noise-free signal than the measurement is).
fODF (MRtrix tournier07 lmax 8, scanner frame; responses dhollander on measured b0 + TRAIN only, shared by every fit;
  fits inside the WM sample, which equals a whole-brain fit there because MSMT-CSD is voxelwise):
  variants  own    the method's own fODF (ownpk: the same fODF scored with the method's own peaks.nii.gz)
            refit  msmt_csd of predicted_full on all scored volumes (b0 + train + val + test; v12: all volumes)
            dc     msmt_csd of measured b0 + train + val + predicted test volumes
            P0     msmt_csd of measured b0 + train + val only
  metrics   as v12 (acc, main_peak_err, cross_2nd_det, single_false_2nd, J, ...). New fiber-count sanity:
            cc_single_false_2nd   single_false_2nd restricted to corpus callosum voxels
            cc_ge2                fraction of CC voxels where the method has >= 2 peaks (ref_cc_ge2 = same for ref)
            CC rule: WM-sample voxels with |x - x_mid| <= 6 voxels (x_mid = brain-mask centre of mass along the first
            voxel axis, the LR axis on these grids) and reference main peak |world x component| >= 0.8 (within ~37 deg
            of left-right). Saved as <out-root>/common/<S>/cc_mask.nii.gz.
Outputs: <out-root>/scores/<S>/<T>/<NAME>.{json,npz}; fODFs in <out-root>/fodf/<S>/<T>/<NAME>/<variant>/.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

ROOT = Path(os.environ["ANGULAR_SR"])
ENV = dict(os.environ, PATH=os.environ["MRTRIX_BIN"] + ":" + os.environ.get("PATH", ""))
NT = os.environ.get("NT", "4")
CAL = {1000: 1.53, 2000: 1.34, 3000: 1.23}
FEAS = {"sp10": 6, "sp6": 4}
SAMPLE_FRAC, SAMPLE_SEED = 0.25, 20261107
MATCH_DEG, REL, ABS_FRAC, LMAX = 25.0, 0.5, 0.1, 8
SH_LAMBDA = 0.006
CC_HALF, CC_LR = 6, 0.8


def sh(cmd):
    subprocess.run([str(c) for c in cmd], check=True, env=ENV)


def ri(p: Path) -> np.ndarray:
    t = p.read_text().replace("\n", ",")
    return np.array(sorted(int(x) for x in t.split(",") if x.strip()), dtype=int)


def shell_of(b: np.ndarray) -> np.ndarray:
    return np.round(np.asarray(b) / 1000) * 1000


@contextmanager
def locked(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def save_like(arr: np.ndarray, ref_img, path: Path):
    hdr = ref_img.header.copy()
    hdr.set_data_dtype(arr.dtype)
    hdr["scl_slope"] = np.nan
    hdr["scl_inter"] = np.nan
    nib.save(nib.Nifti1Image(arr, ref_img.affine, hdr), str(path))


def load_bvec(p: Path) -> np.ndarray:
    g = np.loadtxt(p)
    return g.T if g.shape[0] == 3 and g.shape[1] != 3 else g


def rician_nll(M: torch.Tensor, A: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    s2 = sigma ** 2
    z = M * A / s2
    return (-torch.log(M.clamp_min(1e-12)) * (M > 0) + torch.log(s2) + (M - A) ** 2 / (2 * s2)
            - torch.log(torch.special.i0e(z)))


# ---------------------------------------------------------------- SH helpers (noise-free target)
def sh_basis(bvecs: np.ndarray, kind: str = "descoteaux07") -> tuple[np.ndarray, np.ndarray]:
    """kind descoteaux07 (DIPY, legacy=False) or tournier07 (legacy=False == MRtrix3 SH basis)."""
    from dipy.core.geometry import cart2sphere
    from dipy.reconst.shm import real_sh_descoteaux, real_sh_tournier
    g = bvecs / np.maximum(np.linalg.norm(bvecs, axis=1, keepdims=True), 1e-12)
    _, theta, phi = cart2sphere(g[:, 0], g[:, 1], g[:, 2])
    f = real_sh_descoteaux if kind == "descoteaux07" else real_sh_tournier
    B, _, l = f(LMAX, theta, phi, full_basis=False, legacy=False)
    return B, l


def load_b(p: Path) -> np.ndarray:
    """MRtrix gradient table (x y z b per row, scanner frame)."""
    return np.loadtxt(p, comments="#").reshape(-1, 4)


def fit_ref_sh(ref_dwi: Path, ref_bval: Path, ref_bvec: Path, mask: np.ndarray) -> tuple[dict, dict]:
    """Per-shell order-8 SH fit of the reference attenuation inside `mask` -> {shell: (n_vox, 45)}."""
    b = np.loadtxt(ref_bval)
    g = load_bvec(ref_bvec)
    d = np.asarray(nib.load(str(ref_dwi)).dataobj, dtype=np.float32)[mask]
    b0m = np.maximum(d[:, b < 50].mean(1), 50.0)
    out, info = {}, {"n_b0": int((b < 50).sum()), "lambda_lb": SH_LAMBDA, "lmax": LMAX,
                     "basis": "dipy descoteaux07 legacy=False, FSL bvec frame of the input grid",
                     "units": "attenuation S / max(mean ref b0, 50)", "shells": {}}
    sh_b = shell_of(b)
    for s in sorted(set(sh_b[b >= 50])):
        cols = np.where(sh_b == s)[0]
        B, l = sh_basis(g[cols])
        L = SH_LAMBDA * np.diag((l * (l + 1)) ** 2)
        P = np.linalg.solve(B.T @ B + L, B.T)                                  # (45, n_dirs)
        A = d[:, cols] / b0m[:, None]
        C = (A @ P.T).astype(np.float32)
        fit = C @ B.T
        out[int(s)] = C
        info["shells"][str(int(s))] = {"n_dirs": int(len(cols)),
                                       "fit_rmse_attn": float(np.sqrt(np.mean((fit - A) ** 2)))}
    return out, info


# ---------------------------------------------------------------- context
class Ctx:
    def __init__(self, a):
        self.S, self.T, self.layout = a.subject, a.tag, a.layout
        self.sid = self.S.removesuffix("_nd").removeprefix("hcp_sub")
        self.out = a.out_root
        self.common = self.out / "common" / self.S
        self.ct = self.common / self.T
        self.scores = self.out / "scores" / self.S / self.T
        self.fodf = self.out / "fodf" / self.S / self.T
        self.ref = a.ref_dir or ROOT / "results_v11/hq_ref_indep" / f"hcp_sub{self.sid}"
        self.ref_dwi_dir = a.ref_dwi_dir or (self.ref if (self.ref / "dwi.nii.gz").exists()
                                             else ROOT / "data" / f"hcp_sub{self.sid}_ref" / "preprocessed")
        self.ref_sh_file = a.ref_sh
        self.signal_mask = getattr(a, "signal_mask", None)
        self.ref_shfit = getattr(a, "ref_shfit", None)
        if self.ref_shfit is None and (self.ref / "shfit" / "sh_b1000.nii.gz").exists() and self.ref_sh_file is None:
            self.ref_shfit = self.ref / "shfit"
        self.wm_mask = a.wm_mask or next((self.ref / n for n in ("wm_mask_fa02_ref.nii.gz", "wm_mask_fa02.nii.gz")
                                          if (self.ref / n).exists()), self.ref / "wm_mask_fa02_ref.nii.gz")
        pre = "dwmri" if (self.ref_dwi_dir / "dwmri.nii.gz").exists() else "dwi"
        self.ref_dwi = tuple(self.ref_dwi_dir / f"{pre}.{e}" for e in ("nii.gz", "bval", "bvec"))
        fd = self.ref / "fod" if (self.ref / "fod" / "wmfod.nii.gz").exists() else self.ref
        if self.layout == "v12":
            self.data = a.data_dir or ROOT / "data" / self.S / "preprocessed"
            self.dwi, self.bvec_f, self.bval_f = (self.data / f"dwmri.{e}" for e in ("nii.gz", "bvec", "bval"))
            self.mask = a.mask or self.data / "mask_full.nii.gz"
            self.sigma = self.data / f"sigma11_{self.T}.nii.gz"
            self.test = ri(self.data / f"test_indices_{self.T}.txt")
            self.train = ri(self.data / f"train_indices_{self.T}.txt")
            self.bval = np.loadtxt(self.bval_f)
            self.M = np.setdiff1d(np.arange(len(self.bval)), self.test)              # b0 + train + val
        else:
            self.data = a.data_dir or ROOT / "data_v14" / self.S / "input" / self.T
            self.mask = a.mask or self.data / "mask.nii.gz"
            self.sigma = self.data / "sigma.nii.gz"
            self.test = ri(self.data / "test_indices.txt")
            self.train = ri(self.data / "train_indices.txt")
            self.M = ri(self.data / "input_indices.txt")
            self.dwi, self.bvec_f, self.bval_f = self.assemble_v14()
            self.bval = np.loadtxt(self.bval_f)
        self.b0 = np.where(self.bval < 50)[0]
        self.b0 = np.intersect1d(self.b0, self.M)
        self.BT = np.union1d(self.b0, self.train)                                    # responses
        self.SC = np.union1d(self.M, self.test)                                      # all scored volumes
        self.refs = {"msmt": (fd / "wmfod.nii.gz", fd / "peaks.nii.gz")}
        if (self.ref / "rumba" / "rumba_fod.nii.gz").exists():
            self.refs["rumba"] = (self.ref / "rumba" / "rumba_fod.nii.gz", None)

    # v14: measured volumes in raw order -----------------------------------------
    def assemble_v14(self) -> tuple[Path, Path, Path]:
        d = self.ct
        p, pv, pb = d / "measured_full.nii.gz", d / "measured_full.bvec", d / "measured_full.bval"
        with locked(d / ".lock_asm"):
            if not p.exists():
                inp, te = self.M, self.test
                im = nib.load(str(self.data / "dwi.nii.gz"))
                a = np.asarray(im.dataobj, dtype=np.float32)
                t = np.asarray(nib.load(str(self.data / "test_dwi.nii.gz")).dataobj, dtype=np.float32)
                assert a.shape[-1] == len(inp) and t.shape[-1] == len(te), (a.shape, len(inp), t.shape, len(te))
                n = int(max(inp.max(), te.max())) + 1
                full = np.zeros(a.shape[:3] + (n,), np.float32)
                full[..., inp], full[..., te] = a, t
                b, g = np.zeros(n), np.zeros((n, 3))
                b[inp], g[inp] = np.loadtxt(self.data / "dwi.bval"), load_bvec(self.data / "dwi.bvec")
                b[te], g[te] = np.loadtxt(self.data / "test_dwi.bval"), load_bvec(self.data / "test_dwi.bvec")
                excl = np.setdiff1d(np.arange(n), np.union1d(inp, te))
                b[excl] = 9999   # never a b0 and never in a used set
                if (self.data / "dwi.b").exists() and (self.data / "test_dwi.b").exists():
                    tb = np.zeros((n, 4))
                    tb[:, 2], tb[:, 3] = 1, 9999
                    tb[inp], tb[te] = load_b(self.data / "dwi.b"), load_b(self.data / "test_dwi.b")
                    np.savetxt(d / "measured_full.b", tb, fmt="%.8f")
                save_like(full, im, p)
                np.savetxt(pb, b[None], fmt="%g")
                np.savetxt(pv, g.T, fmt="%.8f")
                (d / "measured_full.json").write_text(json.dumps({"excluded_vols": excl.tolist(), "src": str(self.data)}))
        return p, pv, pb

    def sample(self) -> Path:
        p = self.common / "wm_sample25.nii.gz"
        with locked(self.common / ".lock"):
            if not p.exists():
                img = nib.load(str(self.wm_mask))
                wm = np.asarray(img.dataobj) > 0
                flat = np.flatnonzero(wm.ravel())
                rng = np.random.default_rng(SAMPLE_SEED)
                idx = np.sort(rng.choice(flat, int(round(SAMPLE_FRAC * len(flat))), replace=False))
                np.save(self.common / "wm_sample25.npy", idx)
                m = np.zeros(wm.size, np.uint8)
                m[idx] = 1
                nib.save(nib.Nifti1Image(m.reshape(wm.shape), img.affine), str(p))
                (self.common / "wm_sample25.json").write_text(json.dumps(
                    {"source": str(self.wm_mask), "n_wm": int(len(flat)), "n_sample": int(len(idx)),
                     "frac": SAMPLE_FRAC, "seed": SAMPLE_SEED, "index": "flat C-order voxel indices"}, indent=1))
        return p

    def sel(self) -> np.ndarray:
        return nib.load(str(self.sample())).get_fdata() > 0

    def cc(self, sel: np.ndarray) -> np.ndarray:
        """Corpus-callosum flag for each WM-sample voxel (see module docstring)."""
        p = self.common / "cc_mask.nii.gz"
        with locked(self.common / ".lock_cc"):
            if not p.exists():
                img = nib.load(str(self.mask))
                bm = np.asarray(img.dataobj) > 0
                xmid = float(np.argwhere(bm)[:, 0].mean())
                xyz = np.argwhere(sel)
                pk = np.nan_to_num(np.asarray(nib.load(str(self.refs["msmt"][1])).dataobj, dtype=np.float32)[sel])
                pk = pk.reshape(-1, 3, 3)
                amp = np.linalg.norm(pk, axis=2)
                u = pk[np.arange(len(pk)), amp.argmax(1)] / np.maximum(amp.max(1), 1e-12)[:, None]
                ok = (np.abs(xyz[:, 0] - xmid) <= CC_HALF) & (np.abs(u[:, 0]) >= CC_LR) & (amp.max(1) > 0)
                m = np.zeros(sel.shape, np.uint8)
                m[tuple(xyz[ok].T)] = 1
                nib.save(nib.Nifti1Image(m, img.affine), str(p))
                (self.common / "cc_mask.json").write_text(json.dumps(
                    {"rule": f"WM sample, |x - x_mid| <= {CC_HALF} voxels, |ref main peak x| >= {CC_LR}",
                     "x_mid": xmid, "n_cc": int(ok.sum())}))
        return (nib.load(str(p)).get_fdata() > 0)[sel]

    def resp(self) -> Path:
        d = self.ct / "resp_bt"
        with locked(self.ct / ".lock"):
            if not (d / "csf.txt").exists():
                d.mkdir(parents=True, exist_ok=True)
                tmp = d / "bt.mif"
                sh(["mrconvert", self.dwi, tmp, "-fslgrad", self.bvec_f, self.bval_f,
                    "-coord", "3", ",".join(map(str, self.BT)), "-quiet", "-force"])
                sh(["dwi2response", "dhollander", tmp, d / "wm.txt", d / "gm.txt", d / "csf.txt",
                    "-mask", self.mask, "-quiet", "-force", "-nthreads", NT])
                tmp.unlink()
                (d / "volumes.txt").write_text(",".join(map(str, self.BT)) + "\n")
        return d

    def ref_peaks(self, name: str) -> tuple[Path, Path]:
        fod, pk = self.refs[name]
        if pk is not None:
            return fod, pk
        pk = self.common / f"ref_{name}_peaks.nii.gz"
        samp = self.sample()
        with locked(self.common / ".lock_peaks"):
            if not pk.exists():
                sh(["sh2peaks", fod, pk, "-num", "3", "-mask", samp, "-quiet", "-force", "-nthreads", NT])
        return fod, pk

    def ref_sh(self, m: np.ndarray) -> dict:
        """{shell: (n_mask_vox, 45)} reference SH coefficients inside the brain mask (cached)."""
        if self.ref_shfit is not None:
            b0 = np.maximum(np.asarray(nib.load(str(self.ref_shfit / "b0_mean.nii.gz")).dataobj, dtype=np.float32)[m], 50.0)
            out = {}
            for p in sorted(self.ref_shfit.glob("sh_b*.nii.gz")):
                s = int(p.name[4:].split(".")[0])
                out[s] = np.asarray(nib.load(str(p)).dataobj, dtype=np.float32)[m][:, :45] / b0[:, None]
            return out
        if self.ref_sh_file is not None:
            img = nib.load(str(self.ref_sh_file))
            meta = json.loads(Path(str(self.ref_sh_file).replace(".nii.gz", ".json")).read_text())
            a = np.asarray(img.dataobj, dtype=np.float32)[m]
            return {int(s): a[:, i * 45:(i + 1) * 45] for i, s in enumerate(meta["shells"])}
        p = self.common / "ref_sh_l8.npz"
        with locked(self.common / ".lock_sh"):
            if not p.exists():
                t0 = time.time()
                C, info = fit_ref_sh(*self.ref_dwi, m)
                info.update({"ref_dwi_dir": str(self.ref_dwi_dir), "mask": str(self.mask), "n_vox": int(m.sum()),
                             "seconds": time.time() - t0})
                np.savez(p, **{str(k): v for k, v in C.items()})
                (self.common / "ref_sh_l8.json").write_text(json.dumps(info, indent=1))
        z = np.load(p)
        return {int(k): z[k] for k in z.files}


# ---------------------------------------------------------------- signal
def load_pred(c: Ctx, d: Path, shape: tuple) -> np.ndarray:
    pf, pt = d / "predicted_full.nii.gz", d / "predicted_test.nii.gz"
    if pf.exists():
        raw = np.asarray(nib.load(str(pf)).dataobj, dtype=np.float32)
        assert raw.shape[:3] == shape[:3] and raw.shape[-1] >= c.SC.max() + 1, (raw.shape, shape)
        return raw
    t = np.asarray(nib.load(str(pt)).dataobj, dtype=np.float32)
    assert t.shape[-1] == len(c.test), (t.shape, len(c.test))
    raw = np.zeros(shape, np.float32)
    raw[..., c.test] = t
    return raw


def pred_path(d: Path) -> Path:
    return d / "predicted_full.nii.gz" if (d / "predicted_full.nii.gz").exists() else d / "predicted_test.nii.gz"


def psnr(n, se) -> float:
    return 10 * math.log10(n / se)


def score_signal(c: Ctx, d: Path, do_nf: bool) -> tuple[dict, dict]:
    data = np.asarray(nib.load(str(c.dwi)).dataobj, dtype=np.float32)
    m = nib.load(str(c.signal_mask or c.mask)).get_fdata() > 0
    b0m = np.maximum(data[..., c.b0].mean(-1)[m], 50.0)
    raw = load_pred(c, d, data.shape)
    have_sig = c.sigma.exists()
    if have_sig:
        sig = np.nan_to_num(nib.load(str(c.sigma)).get_fdata().astype(np.float32))[m]
        sig = np.maximum(sig, np.percentile(sig[sig > 0], 1)) / b0m
    shells = shell_of(c.bval)
    te = c.test
    res = {"sigma_file": str(c.sigma) if have_sig else None, "cal": CAL, "n_test": int(len(te)), "n_vox": int(m.sum()),
           "mask": str(c.signal_mask or c.mask), "per_shell": {}}
    nv = int(m.sum())
    vox = {k: np.zeros(nv) for k in ("se", "se_clip", "nll_cal", "nll", "nf_se", "nf_se_meas")}
    if do_nf:
        C = c.ref_sh(m)
        if c.ref_shfit is not None:   # MRtrix basis, scanner frame (amp2sh of the ref signal / ref mean b0)
            g, kind = load_b(c.dwi.parent / "measured_full.b")[:, :3], "tournier07"
            res["nf_target"] = str(c.ref_shfit)
        else:
            g, kind = load_bvec(c.bvec_f), "descoteaux07"
            res["nf_target"] = str(c.ref_sh_file) if c.ref_sh_file else str(c.common / "ref_sh_l8.npz")
    n_tot = 0
    for s in sorted(set(shells[te]) - {0}):
        cols = te[shells[te] == s]
        G = np.maximum(data[m][:, cols] / b0m[:, None], 0)
        P = np.maximum(raw[m][:, cols] / b0m[:, None], 0)
        se = (P.astype(np.float64) - G) ** 2
        sec = (np.clip(P, 0, 1).astype(np.float64) - np.clip(G, 0, 1)) ** 2
        n = G.size
        r = {"n_dirs": int(len(cols)), "psnr": psnr(n, se.sum()), "psnr_clip": psnr(n, sec.sum())}
        if have_sig:
            with torch.no_grad():
                st = torch.from_numpy(sig[:, None])
                Gt, Pt = torch.from_numpy(G), torch.from_numpy(P)
                nll = rician_nll(Gt, Pt, st).double().numpy()
                nllc = rician_nll(Gt, Pt, st * CAL.get(int(s), 1.0)).double().numpy()
            r.update({"nll": float(nll.sum() / n), "nll_cal": float(nllc.sum() / n)})
            vox["nll"] += nll.sum(1)
            vox["nll_cal"] += nllc.sum(1)
        if do_nf:
            B, _ = sh_basis(g[cols], kind)
            Y = C[int(s)].astype(np.float64) @ B.T                       # noise-free reference attenuation
            nse = (P - Y) ** 2
            nsm = (G - Y) ** 2
            r.update({"nf_psnr": psnr(n, nse.sum()), "nf_measured_psnr": psnr(n, nsm.sum())})
            vox["nf_se"] += nse.sum(1)
            vox["nf_se_meas"] += nsm.sum(1)
        res["per_shell"][str(int(s))] = r
        vox["se"] += se.sum(1)
        vox["se_clip"] += sec.sum(1)
        n_tot += n
    res.update({"psnr": psnr(n_tot, vox["se"].sum()), "psnr_clip": psnr(n_tot, vox["se_clip"].sum())})
    if have_sig:
        res.update({"nll": float(vox["nll"].sum() / n_tot), "nll_cal": float(vox["nll_cal"].sum() / n_tot)})
    if do_nf:
        res.update({"nf_psnr": psnr(n_tot, vox["nf_se"].sum()), "nf_measured_psnr": psnr(n_tot, vox["nf_se_meas"].sum())})
    keep = ["se", "se_clip"] + (["nll", "nll_cal"] if have_sig else []) + (["nf_se", "nf_se_meas"] if do_nf else [])
    out = {f"sig_{k}": vox[k].astype(np.float32) for k in keep}
    out["sig_ndirs"] = np.array(len(te))
    return res, out


# ---------------------------------------------------------------- fODFs
def own_to_mrtrix(fod_sh: Path, out: Path):
    """descoteaux07 (legacy=False, bvec frame) -> tournier07 (MRtrix, scanner frame); as needlet_v8/eval/hq_fodf_any.py."""
    from dipy.core.sphere import Sphere
    from dipy.data import get_sphere
    from dipy.reconst.shm import sf_to_sh, sh_to_sf
    img = nib.load(str(fod_sh))
    affine = img.affine
    u = get_sphere(name="repulsion724").vertices
    M3 = affine[:3, :3] / np.linalg.norm(affine[:3, :3], axis=0)
    v = u.copy()
    if np.linalg.det(affine[:3, :3]) > 0:
        v[:, 0] = -v[:, 0]
    w = v @ M3.T
    w /= np.linalg.norm(w, axis=1, keepdims=True)
    Bd = sh_to_sf(np.eye(45), Sphere(xyz=u), sh_order_max=LMAX, basis_type="descoteaux07", legacy=False)
    Tm = sf_to_sh(Bd, Sphere(xyz=w), sh_order_max=LMAX, basis_type="tournier07", legacy=False)
    f = np.asarray(img.dataobj, dtype=np.float32)[..., :45]
    nib.save(nib.Nifti1Image((f @ Tm).astype(np.float32), img.affine), str(out))


def copy_mrtrix(src: Path, out: Path):
    img = nib.load(str(src))
    f = np.asarray(img.dataobj, dtype=np.float32)
    if f.shape[-1] < 45:
        f = np.concatenate([f, np.zeros(f.shape[:-1] + (45 - f.shape[-1],), np.float32)], -1)
    nib.save(nib.Nifti1Image(f[..., :45], img.affine), str(out))


def msmt_fit(c: Ctx, dwi_nii: Path, vols: np.ndarray, out: Path, lmax: int = 8, mask: Path | None = None):
    tmp = out.parent / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    r = c.resp()
    sh(["mrconvert", dwi_nii, tmp / "dwi.mif", "-fslgrad", c.bvec_f, c.bval_f, "-coord", "3", ",".join(map(str, vols)),
        "-quiet", "-force"])
    sh(["dwi2fod", "msmt_csd", tmp / "dwi.mif", r / "wm.txt", tmp / "wm.mif", r / "gm.txt", tmp / "gm.mif", r / "csf.txt",
        tmp / "csf.mif", "-lmax", f"{lmax},0,0", "-mask", mask or c.sample(), "-quiet", "-force", "-nthreads", NT])
    sh(["mrconvert", tmp / "wm.mif", tmp / "wm.nii", "-quiet", "-force"])
    copy_mrtrix(tmp / "wm.nii", out)
    for p in tmp.iterdir():
        p.unlink()
    tmp.rmdir()


def make_full_pred(c: Ctx, d: Path, out: Path, dc: bool):
    """dc: measured + predicted test volumes; else the prediction itself (raw order)."""
    img = nib.load(str(c.dwi))
    a = np.asarray(img.dataobj, dtype=np.float32)
    p = load_pred(c, d, a.shape)
    if dc:
        a[..., c.test] = p[..., c.test]
    else:
        assert (d / "predicted_full.nii.gz").exists(), "refit needs predicted_full.nii.gz"
        a = p[..., :a.shape[-1]]
    save_like(a, img, out)


def build_fod(c: Ctx, name: str, variant: str, src: Path | None, kind: str, force: bool, mask: Path | None = None,
              root: Path | None = None) -> Path:
    d = (root or c.fodf) / name / variant
    fod = d / "fod.nii.gz"
    srcf = src if src is not None else c.dwi
    if fod.exists() and not force and fod.stat().st_mtime > srcf.stat().st_mtime:
        return fod
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if kind == "own_desc":
        own_to_mrtrix(src, fod)
    elif kind == "own_mrtrix":
        copy_mrtrix(src, fod)
    elif kind in ("refit", "dc"):
        tmp = d / "pred.nii"
        make_full_pred(c, src, tmp, kind == "dc")
        msmt_fit(c, tmp, c.SC, fod, mask=mask)
        tmp.unlink()
    elif kind == "measured":
        msmt_fit(c, c.dwi, c.M, fod, mask=mask)
    elif kind == "measured_lmaxfeas":
        msmt_fit(c, c.dwi, c.M, fod, FEAS[c.T], mask=mask)
    (d / "peaks.nii.gz").unlink(missing_ok=True)
    (d / "src.json").write_text(json.dumps({"kind": kind, "src": str(srcf), "resp": str(c.resp()),
                                            "mask": str(mask or c.sample()), "seconds": time.time() - t0}))
    return fod


def load_peaks(path: Path, sel: np.ndarray):
    p = np.nan_to_num(np.asarray(nib.load(str(path)).dataobj, dtype=np.float32)[sel].reshape(-1, 3, 3))
    amp = np.linalg.norm(p, axis=2)
    u = p / np.maximum(amp, 1e-12)[..., None]
    mx = amp.max(1)
    thr = ABS_FRAC * np.median(mx[mx > 0]) if (mx > 0).any() else 0.0
    valid = (amp >= REL * mx[:, None]) & (amp >= thr) & (amp > 0)
    order = np.argsort(-amp, axis=1)
    return np.take_along_axis(u, order[..., None], axis=1), np.take_along_axis(valid, order, axis=1), \
        np.take_along_axis(amp, order, axis=1)


def match(gu, gv, mu, mv):
    cos = np.abs(np.einsum("vik,vjk->vij", gu, mu)).clip(0, 1)
    ang = np.where(gv[:, :, None] & mv[:, None, :], np.degrees(np.arccos(cos)), np.inf)
    gm, mm = np.zeros_like(gv), np.zeros_like(mv)
    gang = np.full(gv.shape, np.nan)
    V = np.arange(len(gu))
    for _ in range(3):
        a = np.where(gm[:, :, None] | mm[:, None, :], np.inf, ang).reshape(len(gu), -1)
        k = a.argmin(1)
        best = a[V, k]
        ok = best <= MATCH_DEG
        i, j = k // 3, k % 3
        gm[V[ok], i[ok]] = True
        mm[V[ok], j[ok]] = True
        gang[V[ok], i[ok]] = best[ok]
    return gm, mm, gang


def score_fod(ref_fod: Path, ref_pk: Path, fod: Path, pk: Path, sel: np.ndarray, cc: np.ndarray) -> tuple[dict, np.ndarray]:
    g = np.asarray(nib.load(str(ref_fod)).dataobj, dtype=np.float32)[sel][:, :45]
    m = np.asarray(nib.load(str(fod)).dataobj, dtype=np.float32)[sel][:, :45]
    a, b = g[:, 1:45], m[:, 1:45]
    na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    acc = np.where((na > 1e-8) & (nb > 1e-8), (a * b).sum(1) / np.maximum(na * nb, 1e-12), np.nan)
    gu, gv, gamp = load_peaks(ref_pk, sel)
    mu, mv, mamp = load_peaks(pk, sel)
    gm, mm, gang = match(gu, gv, mu, mv)
    both = gv[:, 0] & mv[:, 0]
    main = np.degrees(np.arccos(np.abs((gu[:, 0] * mu[:, 0]).sum(1)).clip(0, 1)))
    cross = gv[:, :2].all(1)
    single = gv[:, 0] & ~gv[:, 1]
    sens = float(gm[cross][:, :2].all(1).mean())
    false2 = float((mv[single].sum(1) >= 2).mean())
    ccs = single & cc

    def p2m(amp, c0):
        k = (c0 > 1e-6) & (amp[:, 0] > 0)
        return float(np.median(amp[k, 0] / c0[k]))
    r = {"n_vox": int(sel.sum()), "n_cross": int(cross.sum()), "n_single": int(single.sum()),
         "acc": float(np.nanmean(acc)), "main_peak_err": float(main[both].mean()),
         "detection": float(gm.sum() / gv.sum()), "false_peak": float((mv & ~mm).sum() / max(mv.sum(), 1)),
         "cross_2nd_det": sens, "single_false_2nd": false2, "J": sens - false2,
         "cross_acc": float(np.nanmean(acc[cross])), "cross_matched_err": float(np.nanmean(gang[cross][gm[cross]])),
         "n_peaks_mean": float(mv.sum(1).mean()), "ref_n_peaks_mean": float(gv.sum(1).mean()),
         "sharpness_ratio": p2m(mamp, m[:, 0]) / p2m(gamp, g[:, 0]),
         "n_cc": int(cc.sum()), "n_cc_single": int(ccs.sum()),
         "cc_single_false_2nd": float((mv[ccs].sum(1) >= 2).mean()) if ccs.any() else float("nan"),
         "cc_ge2": float((mv[cc].sum(1) >= 2).mean()) if cc.any() else float("nan"),
         "ref_cc_ge2": float((gv[cc].sum(1) >= 2).mean()) if cc.any() else float("nan"),
         "cc_main_peak_err": float(main[cc & both].mean()) if (cc & both).any() else float("nan")}
    return r, acc.astype(np.float32)


def peaks_of(c: Ctx, fod: Path, mask: Path | None = None) -> Path:
    pk = fod.parent / "peaks.nii.gz"
    if not pk.exists() or pk.stat().st_mtime < fod.stat().st_mtime:
        sh(["sh2peaks", fod, pk, "-num", "3", "-mask", mask or c.sample(), "-quiet", "-force", "-nthreads", NT])
    return pk


def own_fod_of(d: Path) -> tuple[Path, str] | None:
    if (d / "fod_sh.nii.gz").exists():
        return d / "fod_sh.nii.gz", "descoteaux07"
    for n in ("wmfod.nii.gz", "fod.nii.gz"):
        if (d / n).exists():
            return d / n, "tournier07"
    return None


# ---------------------------------------------------------------- driver
def score_method(c: Ctx, name: str, d: Path | None, own: tuple[Path, str] | None, variants: list[str],
                 do_signal: bool, do_fodf: bool, do_nf: bool, force: bool):
    t0 = time.time()
    timing = {}
    c.scores.mkdir(parents=True, exist_ok=True)
    jp, npz = c.scores / f"{name}.json", c.scores / f"{name}.npz"
    res = json.loads(jp.read_text()) if jp.exists() and not force else {}
    arrs = dict(np.load(npz)) if npz.exists() and not force else {}
    res.update({"subject": c.S, "tag": c.T, "method": name, "dir": str(d) if d else None, "layout": c.layout,
                "data_dir": str(c.data), "ref_dir": str(c.ref), "ref_dwi_dir": str(c.ref_dwi_dir),
                "scorer": "experiments/eval_v14/score_v14.py"})
    if do_signal and d is not None:
        res["signal"], a = score_signal(c, d, do_nf)
        arrs.update(a)
        s = res["signal"]
        timing["signal"] = time.time() - t0
        print(f"{c.S} {c.T} {name}: PSNR {s['psnr']:.3f} (clip {s['psnr_clip']:.3f}) NLLcal {s.get('nll_cal', float('nan')):.4f}"
              + (f" nfPSNR {s['nf_psnr']:.3f} (measured {s['nf_measured_psnr']:.3f})" if do_nf else "")
              + " per-shell " + " ".join(f"{k}:{v['psnr']:.2f}/{v.get('nf_psnr', float('nan')):.2f}"
                                         for k, v in s["per_shell"].items()), flush=True)
    if do_fodf:
        jobs = []
        if d is None:
            jobs = [("measured", None, "measured")] + ([("measured_lmaxfeas", None, "measured_lmaxfeas")] if c.T in FEAS else [])
        else:
            if "own" in variants and own is not None:
                jobs.append(("own", own[0], "own_desc" if own[1] == "descoteaux07" else "own_mrtrix"))
            if "refit" in variants and (d / "predicted_full.nii.gz").exists():
                jobs.append(("refit", d, "refit"))
            if "dc" in variants and pred_path(d).exists():
                jobs.append(("dc", d, "dc"))
        sel = c.sel()
        cc = c.cc(sel)
        res.setdefault("fodf", {})
        res["wm_sample"] = str(c.sample())
        res["cc_mask"] = str(c.common / "cc_mask.nii.gz")
        own_pk = d / "peaks.nii.gz" if d is not None and (d / "peaks.nii.gz").exists() else None
        for var, src, kind in jobs:
            t1 = time.time()
            fod = build_fod(c, name, var, src if kind not in ("refit", "dc") else d, kind, force)
            pks = [(var, peaks_of(c, fod))]
            if var == "own" and own_pk is not None:
                pks.append(("ownpk", own_pk))
            for vname, pk in pks:
                res["fodf"][vname] = {"src": str(src) if src else "measured", "kind": kind, "peaks": str(pk)}
                for rn in c.refs:
                    rf, rp = c.ref_peaks(rn)
                    r, acc = score_fod(rf, rp, fod, pk, sel, cc)
                    res["fodf"][vname][rn] = r
                    arrs[f"acc_{vname}_{rn}"] = acc
                    print(f"{c.S} {c.T} {name}_{vname} vs {rn}: ACC {r['acc']:.4f} main {r['main_peak_err']:.2f} "
                          f"sens {r['cross_2nd_det']:.3f} false2 {r['single_false_2nd']:.3f} J {r['J']:.3f} "
                          f"sharp {r['sharpness_ratio']:.2f} | CC n={r['n_cc']} false2 {r['cc_single_false_2nd']:.3f} "
                          f">=2pk {r['cc_ge2']:.3f} (ref {r['ref_cc_ge2']:.3f})", flush=True)
            timing[f"fodf_{var}"] = time.time() - t1
    res["seconds"] = time.time() - t0
    res["timing"] = timing
    jp.write_text(json.dumps(res, indent=1))
    np.savez_compressed(npz, **arrs)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subject", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--layout", choices=["v12", "v14"], default="v12")
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--mask", type=Path, default=None, help="brain mask (default layout mask)")
    ap.add_argument("--signal-mask", type=Path, default=None,
                    help="mask for the signal metrics only (default --mask); e.g. excluding near-zero-b0 edge voxels")
    ap.add_argument("--ref-dir", type=Path, default=None, help="default results_v11/hq_ref_indep/hcp_sub<id>")
    ap.add_argument("--ref-dwi-dir", type=Path, default=None, help="default data/hcp_sub<id>_ref/preprocessed")
    ap.add_argument("--ref-sh", type=Path, default=None, help="precomputed per-shell SH fit (NIfTI + .json with 'shells')")
    ap.add_argument("--ref-shfit", type=Path, default=None,
                    help="dir with MRtrix per-shell sh_b<shell>.nii.gz + b0_mean.nii.gz (scanner frame); default <ref-dir>/shfit if present")
    ap.add_argument("--wm-mask", type=Path, default=None, help="default <ref-dir>/wm_mask_fa02_ref.nii.gz")
    ap.add_argument("--method", action="append", default=[], help="NAME=DIR")
    ap.add_argument("--own", action="append", default=[], help="NAME=PATH[:descoteaux07|tournier07] own fODF override")
    ap.add_argument("--p0", action="store_true", help="also score P0 (MSMT-CSD on measured b0+train+val only)")
    ap.add_argument("--variants", default="own,refit,dc")
    ap.add_argument("--no-signal", action="store_true")
    ap.add_argument("--no-fodf", action="store_true")
    ap.add_argument("--no-nf", action="store_true", help="skip the noise-free PSNR")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out-root", type=Path, default=ROOT / "results_v14/eval/ref_v11indep")
    a = ap.parse_args()
    c = Ctx(a)
    owns = {}
    for spec in a.own:
        n, p = spec.split("=", 1)
        basis = "descoteaux07"
        if p.endswith((":tournier07", ":descoteaux07")):
            p, basis = p.rsplit(":", 1)
        owns[n] = (Path(p), basis)
    variants = a.variants.split(",")
    if a.p0:
        score_method(c, "P0", None, None, variants, False, not a.no_fodf, False, a.force)
    for spec in a.method:
        n, p = spec.split("=", 1)
        d = Path(p)
        d = d.parent if d.name.endswith(".nii.gz") else d
        own = owns.get(n) or own_fod_of(d)
        score_method(c, n, d, own, variants, not a.no_signal, not a.no_fodf, not a.no_nf, a.force)


if __name__ == "__main__":
    main()
