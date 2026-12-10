"""Shared paths and readouts for final_eval: fod2fixel at a chosen FMLS peak threshold, own_s0 builder (subject-generic copy
of e2e/code/own_fix.py), decomposition (decomp.Decomposer K3/it10/ref1, cached under final_eval) and in-process scoring vs
ref_f2f (WM = ref FA > 0.2; crossing = ref_f2f count >= 2) with fixel_val_v14.metrics + score_B.extra."""
from __future__ import annotations

import shutil
import os
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

V14 = Path(__file__).resolve().parents[3]
B = V14 / "b_midl"
FE = B / "final_eval"
sys.path[:0] = [str(V14), str(V14 / "bridge"), str(B / "fiberscore"), str(B / "e2e/code")]
from decomp import Decomposer  # noqa: E402
from dec_ro2 import apply_rule, to_met  # noqa: E402
from drefit import read_resp  # noqa: E402
from fixel_val_v14 import MAXF, ROOT, metrics  # noqa: E402
from model_v11 import sh_basis  # noqa: E402
from predict_v14 import desc_to_mrtrix_matrix  # noqa: E402
from score_B import extra, unit_peak_amp  # noqa: E402

MR = os.environ["MRTRIX_BIN"] + "/"
KEYS = ("count_agreement", "method_false_fixels_per_vox", "fixel_f1", "fixel_precision", "fixel_recall", "frac_r",
        "disp_rho_dominant", "disp_rho_dd", "ang_err_mean", "ref_fixels_matched")


def wm_mask(S: str) -> tuple[Path, np.ndarray, np.ndarray]:
    p = ROOT / "data_v14" / S / "ref/wm_mask_fa02.nii.gz"
    img = nib.load(str(p))
    return p, img.get_fdata() > 0, img.affine


def parse_fixels(out: Path, m: np.ndarray) -> dict:
    """Same parsing as fixel_val_v14.fixels (strides forced positive, sorted by afd)."""
    def sh(c):
        subprocess.run([str(x) for x in c], check=True)
    sh([MR + "mrconvert", out / "index.mif", out / "index.nii", "-quiet", "-force"])
    for f in ("directions", "afd", "disp"):
        sh([MR + "mrconvert", out / f"{f}.mif", out / f"{f}.nii", "-strides", "1,2,3", "-quiet", "-force"])
    idx = np.asarray(nib.load(str(out / "index.nii")).dataobj)[m]
    d = np.asarray(nib.load(str(out / "directions.nii")).dataobj, np.float32).reshape(-1, 3)
    afd = np.asarray(nib.load(str(out / "afd.nii")).dataobj, np.float32).reshape(-1)
    disp = np.asarray(nib.load(str(out / "disp.nii")).dataobj, np.float32).reshape(-1)
    V = idx.shape[0]
    D, A, Sd = np.zeros((V, MAXF, 3), np.float32), np.zeros((V, MAXF), np.float32), np.zeros((V, MAXF), np.float32)
    cnt = idx[:, 0].astype(int)
    assert cnt.max(initial=0) <= MAXF, f"{cnt.max()} fixels in a voxel > MAXF={MAXF}"
    for j in range(MAXF):
        sel = cnt > j
        o = idx[sel, 1].astype(int) + j
        D[sel, j], A[sel, j], Sd[sel, j] = d[o], afd[o], disp[o]
    order = np.argsort(-A, 1)
    return {"dirs": np.take_along_axis(D, order[..., None], 1), "afd": np.take_along_axis(A, order, 1),
            "disp": np.take_along_axis(Sd, order, 1), "count": cnt}


def f2f(fod: Path, mpath: Path, m: np.ndarray, work: Path, thr: float, nt: int = 4) -> dict:
    """fod2fixel with -fmls_peak_value thr (all other options default, as fixel_val_v14); work dir removed after parsing."""
    out = work / f"thr{thr:g}"
    if out.exists():
        shutil.rmtree(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([MR + "fod2fixel", str(fod), str(out), "-mask", str(mpath), "-afd", "afd.mif", "-disp", "disp.mif",
                    "-fmls_peak_value", f"{thr:g}", "-quiet", "-nthreads", str(nt)], check=True)
    r = parse_fixels(out, m)
    shutil.rmtree(out)
    return r


def ref_fixels(S: str, m: np.ndarray) -> dict:
    rc = B / "fiberscore/work" / S / "ref_fixels"                       # read-only, built by fiberscore (default FMLS)
    assert (rc / ".strides_ok").exists()
    idx = np.asarray(nib.load(str(rc / "index.nii")).dataobj)[m]
    d = np.asarray(nib.load(str(rc / "directions.nii")).dataobj, np.float32).reshape(-1, 3)
    afd = np.asarray(nib.load(str(rc / "afd.nii")).dataobj, np.float32).reshape(-1)
    disp = np.asarray(nib.load(str(rc / "disp.nii")).dataobj, np.float32).reshape(-1)
    V = idx.shape[0]
    D, A, Sd = np.zeros((V, MAXF, 3), np.float32), np.zeros((V, MAXF), np.float32), np.zeros((V, MAXF), np.float32)
    cnt = idx[:, 0].astype(int)
    assert cnt.max(initial=0) <= MAXF, f"{cnt.max()} fixels in a voxel > MAXF={MAXF}"
    for j in range(MAXF):
        sel = cnt > j
        o = idx[sel, 1].astype(int) + j
        D[sel, j], A[sel, j], Sd[sel, j] = d[o], afd[o], disp[o]
    order = np.argsort(-A, 1)
    return {"dirs": np.take_along_axis(D, order[..., None], 1), "afd": np.take_along_axis(A, order, 1),
            "disp": np.take_along_axis(Sd, order, 1), "count": cnt}


def score(ref: dict, met: dict) -> dict:
    cross = ref["count"] >= 2
    res = {}
    for reg, sel in (("wm", np.ones_like(cross)), ("crossing", cross)):
        r = metrics(ref, met, sel)
        r.update(extra(ref, met, sel))
        res[reg] = {k: r[k] for k in KEYS}
    return res


def build_own_s0(pred: Path, resp_wm: Path, S: str, out: Path) -> Path:
    """own fODF x sqrt(4 pi) max(mean b0, 50) / resp b0 per voxel, l > 0 x model s0 (MRtrix tournier07 scanner frame)."""
    if out.exists():
        return out
    _, m, _ = wm_mask(S)
    pimg = nib.load(str(pred / "predicted_full.nii.gz"))
    bval = np.loadtxt(pred / "predicted_full.bval")
    b0m = np.maximum(np.asarray(pimg.dataobj, np.float32)[m][:, bval < 50].mean(1), 50.0)
    u = np.sqrt(4 * np.pi) * b0m / read_resp(resp_wm)[0, 0]
    f = np.asarray(nib.load(str(pred / "fod_sh.nii.gz")).dataobj, np.float64)[m][:, :45]
    f = f @ desc_to_mrtrix_matrix(pimg.affine).astype(np.float64)
    s0 = np.asarray(nib.load(str(pred / "s0.nii.gz")).dataobj, np.float64)[m]
    _, lv = sh_basis(np.array([[0, 0, 1.0]]), 8)
    v = f * u[:, None] * np.where(lv[None] > 0, s0[:, None], 1.0)
    vol = np.zeros(m.shape + (45,), np.float32)
    vol[m] = v
    h = pimg.header.copy()
    h.set_data_dtype(np.float32)
    out.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(vol, pimg.affine, h), str(out))
    return out


def decompose(fod: Path, m: np.ndarray, cache: Path) -> dict:
    """decomp.Decomposer(3, 10, 1) on a tournier07 scanner-frame fODF (converted to the v11 bvec frame), as dec_ro2."""
    if cache.exists():
        return dict(np.load(cache))
    im = nib.load(str(fod))
    f = np.asarray(im.dataobj, np.float32)[m][:, :45] @ np.linalg.inv(desc_to_mrtrix_matrix(im.affine)).astype(np.float32)
    Dc = Decomposer(3, 10, 1)
    u, w, k = [], [], []
    with torch.no_grad():
        for s in range(0, len(f), 8192):
            d = Dc(torch.from_numpy(f[s:s + 8192]))
            u.append(d["u"].numpy()); w.append(d["w"].numpy()); k.append(d["kappa"].numpy())
    u, w, k = np.concatenate(u), np.concatenate(w), np.concatenate(k)
    Bm = sh_basis(u.reshape(-1, 3).astype(np.float64), 8)[0].reshape(len(f), 3, 45)
    fu = np.einsum("vkc,vc->vk", Bm, f).astype(np.float32)
    amp1 = np.zeros_like(k)
    on = k > 0
    amp1[on] = unit_peak_amp(k[on].astype(np.float64), np.zeros(on.sum()))
    z = {"u": u, "w": w, "kappa": k, "fu": fu, "amp1": amp1}
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **z)
    return z


def rule_met(z: dict, affine, r: float, a: float) -> dict:
    """R1 family: merge 45 deg (avg axis), drop w < r x max w, drop if fODF(u) < a, disp = w / fODF(u). R1 = (0.1, 0.1)."""
    u, w, d = apply_rule(z, 45.0, "avg", 0.0, r, a, "data")
    return to_met(u, w, d, affine)
