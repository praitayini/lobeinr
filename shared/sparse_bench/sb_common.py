"""Sparse-benchmark data access: v7 common.py (copied) with a split tag (train/val/test_indices_<tag>.txt)."""
from __future__ import annotations

import os
from pathlib import Path

import nibabel as nib
import numpy as np

from common import B0_THR, Subject, nominal_shell, read_indices  # copied from needlet_v7_paper/eval

ROOT = Path(os.environ["ANGULAR_SR"])
SUBJECTS = ("ppmi_sub3105", "hcp_sub100610_b1000", "hcp_sub100610")


def data_dir(subject: str) -> Path:
    return ROOT / "data" / subject / "preprocessed"


def load_subject_tag(subject_or_dir: str | Path, tag: str = "v7") -> Subject:
    d = Path(subject_or_dir)
    if not d.exists():
        d = data_dir(str(subject_or_dir))
    img = nib.load(str(d / "dwmri.nii.gz"))
    data = np.asarray(img.dataobj, dtype=np.float32)
    seen = nib.load(str(d / "mask.nii.gz")).get_fdata() > 0
    mask = nib.load(str(d / "mask_full.nii.gz")).get_fdata() > 0
    bvals = np.loadtxt(d / "dwmri.bval")
    bvecs = np.loadtxt(d / "dwmri.bvec")
    if bvecs.shape[0] == 3:
        bvecs = bvecs.T
    b0_idx = np.where(bvals < B0_THR)[0]
    diff_idx = np.where(bvals >= B0_THR)[0]
    tr = read_indices(d / f"train_indices_{tag}.txt")
    va = read_indices(d / f"val_indices_{tag}.txt")
    te = read_indices(d / f"test_indices_{tag}.txt")
    assert set(tr) | set(va) | set(te) == set(diff_idx.tolist())
    assert len(tr) + len(va) + len(te) == len(diff_idx)
    shell_of = {int(i): nominal_shell(bvals[i]) for i in diff_idx}
    return Subject(d, img, data, mask, seen, bvals, bvecs, b0_idx, diff_idx,
                   np.sort(tr), np.sort(va), np.sort(te), shell_of)
