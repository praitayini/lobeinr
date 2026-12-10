"""Subject loading for Needlet v9 (shared by train_v11.py and the dev evaluator).

Preprocessing matches experiments/needlet_v7_paper (dataset.py / eval/common.py):
attenuation = S / max(mean_b0, 50) clipped [0, 1]; coords = (voxel - shape/2) / (shape/2);
b0 patches = mean-b0 / p99(mean-b0 inside the training mask), clipped [0, 1], zero-padded.
The direction split is read from <split_dir or data_dir>/{train,val,test}_indices_<SPLIT_TAG>.txt (indices into
all volumes). Dev splits (experiments/needlet_v11/dev/splits/<subject>) only partition the v7 TRAINING directions.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np

B0_THR = 50.0
B0_FLOOR = 50.0


def read_indices(path: Path) -> np.ndarray:
    return np.array(sorted(int(x) for x in path.read_text().replace("\n", ",").split(",") if x.strip()), dtype=int)


def nominal_shell(b: float) -> int:
    return int(np.round(b / 1000.0) * 1000)


@dataclass
class Subject:
    data_dir: Path
    img: nib.Nifti1Image
    data: np.ndarray            # (X, Y, Z, N) float32
    mask_full: np.ndarray       # prediction / evaluation mask
    mask_train: np.ndarray      # voxels used for training (MASK env)
    bvals: np.ndarray
    bvecs: np.ndarray           # (N, 3)
    b0_idx: np.ndarray
    diff_idx: np.ndarray
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    b_max: float

    @property
    def b0_mean(self) -> np.ndarray:
        return self.data[..., self.b0_idx].mean(-1)

    def shells(self) -> list[int]:
        return sorted({nominal_shell(self.bvals[i]) for i in self.diff_idx})

    def shell_of(self, vols: np.ndarray) -> np.ndarray:
        return np.array([nominal_shell(self.bvals[i]) for i in vols], dtype=int)


def load_subject(data_dir: str | Path, split_tag: str = "v7", mask_name: str = "mask_full",
                 split_dir: str | Path | None = None) -> Subject:
    d = Path(data_dir)
    sd = Path(split_dir) if split_dir else d
    img = nib.load(str(d / "dwmri.nii.gz"))
    data = np.asarray(img.dataobj, dtype=np.float32)
    mask_full = nib.load(str(d / "mask_full.nii.gz")).get_fdata() > 0
    mask_train = nib.load(str(d / f"{mask_name}.nii.gz")).get_fdata() > 0
    assert not (mask_train & ~mask_full).any(), "training mask must lie inside mask_full"
    bvals = np.loadtxt(d / "dwmri.bval")
    bvecs = np.loadtxt(d / "dwmri.bvec")
    if bvecs.shape[0] == 3:
        bvecs = bvecs.T
    b0_idx = np.where(bvals < B0_THR)[0]
    diff_idx = np.where(bvals >= B0_THR)[0]
    tr = read_indices(sd / f"train_indices_{split_tag}.txt")
    va = read_indices(sd / f"val_indices_{split_tag}.txt")
    te = read_indices(sd / f"test_indices_{split_tag}.txt")
    allv = set(tr) | set(va) | set(te)
    assert allv <= set(diff_idx.tolist()), "split contains b0 volumes"
    assert not (set(tr) & set(va)) and not (set(tr) & set(te)) and not (set(va) & set(te)), "overlapping split"
    return Subject(d, img, data, mask_full, mask_train, bvals, bvecs, b0_idx, diff_idx, tr, va, te,
                   float(bvals[diff_idx].max()))


def attenuation_full(subj: Subject, clip: bool = False) -> np.ndarray:
    """(n_full_voxels, n_diff) attenuation S / max(mean_b0, 50) in np.argwhere(mask_full) order, diff_idx column order.

    Values above 1 are noise and are kept unless `clip` (the legacy v8 [0, 1] clip); magnitude data are >= 0.
    """
    b0s = np.maximum(subj.b0_mean, B0_FLOOR)[subj.mask_full]
    a = subj.data[subj.mask_full][:, subj.diff_idx] / b0s[:, None]
    return (np.clip(a, 0.0, 1.0) if clip else np.maximum(a, 0.0)).astype(np.float32)


def sigma_attenuation(subj: Subject, sigma_file: str | Path) -> np.ndarray:
    """(n_full_voxels,) Rician sigma in attenuation units, sigma / max(mean_b0, 50), from a raw-unit sigma map that was
    estimated on b0 + training volumes only. Zero/NaN sigma (edge voxels) is floored at the 1st percentile in the mask."""
    s = np.nan_to_num(nib.load(str(sigma_file)).get_fdata().astype(np.float32))[subj.mask_full]
    floor = float(np.percentile(s[s > 0], 1))
    s = np.maximum(s, floor)
    return (s / np.maximum(subj.b0_mean, B0_FLOOR)[subj.mask_full]).astype(np.float32)


def frame_matrix(affine: np.ndarray) -> np.ndarray:
    """3x3 map from a unit direction in the gradient-table (FSL bvec) frame to a voxel-index displacement of one voxel
    (of the smallest voxel size). FSL bvecs are in voxel axes with x negated when det(affine) > 0."""
    vs = np.linalg.norm(affine[:3, :3], axis=0)
    flip = np.diag([-1.0 if np.linalg.det(affine[:3, :3]) > 0 else 1.0, 1.0, 1.0])
    return (np.diag(vs.min() / vs) @ flip).astype(np.float32)


def coords_of(vox: np.ndarray, shape) -> np.ndarray:
    s = np.array(shape, dtype=np.float32)
    return ((vox.astype(np.float32) - s / 2) / (s / 2)).astype(np.float32)


def b0_norm_padded(subj: Subject, pad: int) -> tuple[np.ndarray, float]:
    b0 = subj.b0_mean
    sel = b0[subj.mask_train]
    b0_scale = float(np.percentile(sel, 99)) if sel.size else 1.0
    b0n = np.clip(b0 / max(b0_scale, 1.0), 0.0, 1.0).astype(np.float32)
    return np.pad(b0n, pad, mode="constant"), b0_scale


def shell_groups(subj: Subject) -> list[dict]:
    """Per nominal shell: q (mean b/b_max of the shell's TRAIN directions) and the diff-column
    indices (into diff_idx order) of its train / val / test / all directions."""
    col = {int(v): i for i, v in enumerate(subj.diff_idx)}
    out = []
    for sh in subj.shells():
        def cols(vols):
            return np.array([col[int(v)] for v in vols if nominal_shell(subj.bvals[v]) == sh], dtype=int)
        tr = cols(subj.train_idx)
        assert len(tr) > 0, f"shell {sh} has no training directions"
        q = float(np.mean(subj.bvals[subj.diff_idx[tr]]) / subj.b_max)
        out.append({"shell": sh, "q": q, "train": tr, "val": cols(subj.val_idx), "test": cols(subj.test_idx),
                    "all": cols(subj.diff_idx)})
    return out


def estimate_response(subj: Subject) -> tuple[np.ndarray, float]:
    """Single-fiber tensor response from b0 + TRAINING directions only (DIPY auto_response_ssst)."""
    from dipy.core.gradients import gradient_table
    from dipy.reconst.csdeconv import auto_response_ssst
    vols = np.concatenate([subj.b0_idx, subj.train_idx])
    gtab = gradient_table(subj.bvals[vols], bvecs=subj.bvecs[vols])
    data = subj.data[..., vols] * subj.mask_full[..., None]
    response, ratio = auto_response_ssst(gtab, data, roi_radii=10, fa_thr=0.7)
    evals = np.asarray(response[0], dtype=np.float64)
    return evals, float(ratio)


def estimate_response_mrtrix(subj: Subject, nthreads: int = 8, algo: str = "tournier", return_iso: bool = False):
    """`dwi2response tournier` on b0 + TRAINING directions inside mask_full (single shell: the shell
    with the most training directions). Returns the zonal SH coefficients c_l (l = 0, 2, 4, 6, 8; MRtrix
    m=0 normalisation) of that shell's response."""
    import os
    import subprocess
    import tempfile
    vols = np.concatenate([subj.b0_idx, subj.train_idx])
    env = dict(os.environ, PATH=os.environ["MRTRIX_BIN"] + ":" + os.environ.get("PATH", ""))
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        nib.save(nib.Nifti1Image(subj.data[..., vols], subj.img.affine), str(t / "dwi.nii.gz"))
        np.savetxt(t / "dwi.bval", subj.bvals[vols][None], fmt="%g")
        np.savetxt(t / "dwi.bvec", subj.bvecs[vols].T, fmt="%.8f")
        nib.save(nib.Nifti1Image(subj.mask_full.astype(np.uint8), subj.img.affine), str(t / "mask.nii.gz"))
        outs = [str(t / "rf.txt")] + ([str(t / "gm.txt"), str(t / "csf.txt")] if algo == "dhollander" else [])
        subprocess.run(["dwi2response", algo, str(t / "dwi.nii.gz"), *outs,
                        "-fslgrad", str(t / "dwi.bvec"), str(t / "dwi.bval"), "-mask", str(t / "mask.nii.gz"),
                        "-quiet", "-force", "-nthreads", str(nthreads)], check=True, env=env)
        rows = [r for r in (t / "rf.txt").read_text().splitlines() if r.strip() and not r.startswith("#")]
        extra = {}
        if algo == "dhollander":
            for k in ("gm", "csf"):
                extra[k] = np.array([float(r.split()[0]) for r in (t / f"{k}.txt").read_text().splitlines()
                                     if r.strip() and not r.startswith("#")])
    if algo == "dhollander":
        out = np.zeros((len(rows), 5))
        for i, r in enumerate(rows):
            c = np.array([float(x) for x in r.split()])[:5]
            out[i, :len(c)] = c
        if return_iso:
            return out, extra
        return out
    c = np.array([float(x) for x in rows[-1].split()])
    out = np.zeros(5)
    out[:min(5, len(c))] = c[:5]
    return out


def estimate_noise_sigma(subj: Subject, order: int = 4) -> float:
    """Global noise sigma (raw signal units) from TRAINING directions only: per voxel, residual variance of an
    order-`order` SH fit to the most-sampled shell, dof-corrected; median over mask_full voxels with b0 > p50."""
    from model_v11 import sh_basis
    shells = subj.shell_of(subj.train_idx)
    vals, cnt = np.unique(shells, return_counts=True)
    sh = vals[np.argmax(cnt)]
    vols = subj.train_idx[shells == sh]
    while order > 0 and len(vols) < (order + 1) * (order + 2) // 2 + 4:
        order -= 2
    B, _ = sh_basis(subj.bvecs[vols], order)
    S = subj.data[subj.mask_full][:, vols].astype(np.float64)
    b0 = subj.b0_mean[subj.mask_full]
    S = S[b0 > np.percentile(b0, 50)]
    coef, *_ = np.linalg.lstsq(B, S.T, rcond=None)
    res = S.T - B @ coef
    var = (res ** 2).sum(0) / max(len(vols) - B.shape[1], 1)
    return float(np.sqrt(np.median(var)))


def estimate_noise_sigma_map(subj: Subject, order: int = 2, smooth_vox: float = 2.0) -> np.ndarray:
    """Per-voxel noise sigma volume (raw units) from TRAINING directions only: per shell, residual of an order-`order`
    SH fit, pooled over shells with dof correction, then Gaussian-smoothed (FWHM ~ 2.35 x smooth_vox voxels)."""
    from scipy.ndimage import gaussian_filter
    from model_v11 import sh_basis
    shells = subj.shell_of(subj.train_idx)
    m = subj.mask_full
    ss = np.zeros(int(m.sum()))
    dof = 0
    for sh in np.unique(shells):
        vols = subj.train_idx[shells == sh]
        B, _ = sh_basis(subj.bvecs[vols], order)
        if len(vols) <= B.shape[1]:
            continue
        S = subj.data[m][:, vols].astype(np.float64)
        coef, *_ = np.linalg.lstsq(B, S.T, rcond=None)
        ss += ((S.T - B @ coef) ** 2).sum(0)
        dof += len(vols) - B.shape[1]
    var = np.zeros(m.shape)
    var[m] = ss / max(dof, 1)
    w = gaussian_filter(m.astype(float), smooth_vox)
    sm = gaussian_filter(var, smooth_vox) / np.maximum(w, 1e-6)
    out = np.sqrt(np.maximum(sm, 0)) * m
    return out.astype(np.float32)
