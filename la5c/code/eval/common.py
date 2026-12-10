"""Shared data loading and preprocessing for the v7 paper evaluation.

Every eval script goes through these helpers so that the split, the attenuation
definition (S / max(mean_b0, 50), clipped [0, 1]), shell grouping and masks are identical.
Predictions cover mask_full.nii.gz (full brain); mask.nii.gz is the training-voxel mask.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np

B0_THR = 50.0
B0_FLOOR = 50.0


@dataclass
class Subject:
    data_dir: Path
    img: nib.Nifti1Image
    data: np.ndarray          # (X, Y, Z, N) float32 raw
    mask: np.ndarray          # (X, Y, Z) bool: evaluation/prediction mask = mask_full.nii.gz (full brain)
    seen: np.ndarray          # (X, Y, Z) bool: training voxels = mask.nii.gz (HCP: 26% random sample)
    bvals: np.ndarray         # (N,)
    bvecs: np.ndarray         # (N, 3)
    b0_idx: np.ndarray
    diff_idx: np.ndarray      # indices into all volumes, ascending
    train_idx: np.ndarray     # indices into all volumes
    val_idx: np.ndarray
    test_idx: np.ndarray
    shell_of: dict            # volume index -> nominal shell (e.g. 1000)

    def regions(self) -> dict:
        """Voxel sets as boolean selectors over the full-mask voxels (np.argwhere(mask) order):
        seen (training mask), unseen (full minus training; omitted when empty), full."""
        seen_in = self.seen[self.mask]
        out = {"seen": seen_in}
        if (~seen_in).any():
            out["unseen"] = ~seen_in
        out["full"] = np.ones_like(seen_in)
        return out

    @property
    def b0_mean(self) -> np.ndarray:
        return self.data[..., self.b0_idx].mean(-1)

    @property
    def b0_safe(self) -> np.ndarray:
        return np.maximum(self.b0_mean, B0_FLOOR)

    @property
    def shells(self) -> list[int]:
        return sorted(set(self.shell_of.values()))

    def shell_vols(self, shell: int, subset: np.ndarray | None = None) -> np.ndarray:
        idx = self.diff_idx if subset is None else subset
        return np.array([i for i in idx if self.shell_of[int(i)] == shell], dtype=int)


def nominal_shell(b: float) -> int:
    return int(np.round(b / 1000.0) * 1000)


def read_indices(path: Path) -> np.ndarray:
    return np.array([int(x) for x in path.read_text().replace("\n", ",").split(",") if x.strip()], dtype=int)


def load_subject(data_dir: str | Path, dwi_path: str | Path | None = None,
                 n_train: int | None = None, n_val: int | None = None,
                 split_tag: str | None = None) -> Subject:
    """Load a subject; the split comes from {train,val,test}_indices_<split_tag>.txt
    (split_tag defaults to $SPLIT_TAG, else v7).

    If n_train/n_val are given they are cross-checked against a fresh
    RandomState(42) permutation (the training split definition).
    """
    d = Path(data_dir)
    img = nib.load(str(dwi_path or d / "dwmri.nii.gz"))
    data = np.asarray(img.dataobj, dtype=np.float32)
    seen = nib.load(str(d / "mask.nii.gz")).get_fdata() > 0
    full_path = d / "mask_full.nii.gz"
    mask = (nib.load(str(full_path)).get_fdata() > 0) if full_path.exists() else seen.copy()
    assert not (seen & ~mask).any(), "training mask must lie inside mask_full"
    bvals = np.loadtxt(d / "dwmri.bval")
    bvecs = np.loadtxt(d / "dwmri.bvec")
    if bvecs.shape[0] == 3 and bvecs.shape[1] != 3:
        bvecs = bvecs.T
    elif bvecs.shape[0] == 3 and bvecs.shape[1] == 3:
        bvecs = bvecs.T  # FSL layout (3 x N) is the convention here
    b0_idx = np.where(bvals < B0_THR)[0]
    diff_idx = np.where(bvals >= B0_THR)[0]
    tag = split_tag or os.environ.get("SPLIT_TAG", "v7")
    train = read_indices(d / f"train_indices_{tag}.txt")
    val = read_indices(d / f"val_indices_{tag}.txt")
    test = read_indices(d / f"test_indices_{tag}.txt")
    assert set(train) | set(val) | set(test) <= set(diff_idx.tolist()), "split contains non-diffusion volumes"
    if (set(train) | set(val) | set(test)) != set(diff_idx.tolist()):
        print(f"note: split {tag} does not cover all diffusion volumes")
    if n_train is not None and tag == "v7":
        perm = np.random.RandomState(42).permutation(len(diff_idx))
        exp_train = np.sort(diff_idx[perm[:n_train]])
        exp_val = np.sort(diff_idx[perm[n_train:n_train + (n_val or 0)]])
        assert np.array_equal(exp_train, np.sort(train)), "train indices file != RandomState(42) split"
        if n_val is not None:
            assert np.array_equal(exp_val, np.sort(val)), "val indices file != RandomState(42) split"
    shell_of = {int(i): nominal_shell(bvals[i]) for i in diff_idx}
    return Subject(d, img, data, mask, seen, bvals, bvecs, b0_idx, diff_idx,
                   np.sort(train), np.sort(val), np.sort(test), shell_of)


def attenuation(data: np.ndarray, b0_safe: np.ndarray, vols: np.ndarray) -> np.ndarray:
    """S/S0 for the given volumes, b0 floored at 50, clipped to [0, 1]."""
    return np.clip(data[..., vols] / b0_safe[..., None], 0.0, 1.0)


def save_raw_prediction(subj: Subject, atten_full: np.ndarray, out_dir: Path, clip: bool = True) -> Path:
    """Write predicted_full.nii.gz in raw scale.

    atten_full: (n_mask_voxels, n_diff) attenuation at subj.diff_idx order.
    Attenuation is clipped to [0, 1], multiplied by the floored mean b0; b0 volumes
    are the measured ones; voxels outside the mask are zero.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    out = np.zeros(subj.data.shape, dtype=np.float32)
    out[..., subj.b0_idx] = subj.data[..., subj.b0_idx]
    out[~subj.mask] = 0.0
    b0s = subj.b0_safe[subj.mask]
    vals = (np.clip(atten_full, 0.0, 1.0) if clip else np.maximum(atten_full, 0.0)) * b0s[:, None]
    tmp = out[subj.mask]
    tmp[:, subj.diff_idx] = vals.astype(np.float32)
    out[subj.mask] = tmp
    hdr = subj.img.header.copy()
    hdr.set_data_dtype(np.float32)
    hdr["scl_slope"] = np.nan
    hdr["scl_inter"] = np.nan
    path = out_dir / "predicted_full.nii.gz"
    nib.save(nib.Nifti1Image(out, subj.img.affine, hdr), str(path))
    for ext in ("bval", "bvec"):
        (out_dir / f"predicted_full.{ext}").write_text((subj.data_dir / f"dwmri.{ext}").read_text())
    return path


def write_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float))
