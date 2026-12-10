"""Phase-2 shim of plots/fig12/extract.py: only the helpers the window / fixel scripts import (read_fixels, pad,
missed_second copied verbatim; match = the scorer's fixel_val_v14.match). BM points nowhere so every caller falls back
to the phase-2 reference fixels (MP/eval/work/ref_fixels/<S>)."""
import os
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

ROOT = Path(os.environ["DATA_ROOT"])
MP = ROOT / "midl_paper"
BM = Path("/nonexistent_bmidl_use_phase2_ref_fixels")
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "shared/needlet_v14"))
from fixel_val_v14 import match  # noqa: E402,F401

MAXF = 4


def read_fixels(d: Path):
    idx = np.asarray(nib.load(str(d / "index.nii")).dataobj)
    dirs = np.asarray(nib.load(str(d / "directions.nii")).dataobj, np.float32).reshape(-1, 3)
    afd = np.asarray(nib.load(str(d / "afd.nii")).dataobj, np.float32).reshape(-1)
    return idx, dirs, afd


def pad(idx, dirs, afd, vox):
    """vox (V, 3) -> dirs (V, MAXF, 3), afd (V, MAXF) sorted by afd (descending, as fod2fixel)."""
    D = np.zeros((len(vox), MAXF, 3), np.float32)
    A = np.zeros((len(vox), MAXF), np.float32)
    for v, (i, j, k) in enumerate(vox):
        n, off = int(idx[i, j, k, 0]), int(idx[i, j, k, 1])
        n = min(n, MAXF)
        a = afd[off:off + n]
        o = np.argsort(-a)
        D[v, :n] = dirs[off:off + n][o]
        A[v, :n] = a[o]
    return D, A


def missed_second(rd, ra, md, ma):
    """score.py rec2 per voxel: True where ref has >= 2 fixels and the 2nd is not found (< 20 deg, distinct fixel)."""
    cross = (ra > 0).sum(1) >= 2
    ok = ma > 0
    a1 = np.where(ok, np.rad2deg(np.arccos(np.clip(np.abs(np.einsum("nkc,nc->nk", md, rd[:, 0])), 0, 1))), 90)
    a2 = np.where(ok, np.rad2deg(np.arccos(np.clip(np.abs(np.einsum("nkc,nc->nk", md, rd[:, 1])), 0, 1))), 90)
    got = (a2.min(1) < 20) & (a2.argmin(1) != a1.argmin(1))
    return cross & ~got, cross
