"""Fixels for 2D (FiberField-style) panels: for a square region of the coronal slice (centre i,k, half-width h), fod2fixel
fixels of the reference and of each method's MSMT-CSD refit (cached f2f_refit_default: MRtrix fod2fixel defaults, peak
amplitude threshold 0.1), false fixels (no reference fixel within 25 deg, fixel_val_v14.match) and missed second fibres
(reference voxel with >= 2 fixels whose 2nd is not found within 20 deg). Output plots/work/fx2d_<S>_<tag>.npz.
Usage: fixel2d_extract.py <S> <tag> <i,k> <h> <m1,...>
"""
import os
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

MP = Path(os.environ["MP"])
sys.path.insert(0, str(Path(__file__).resolve().parent / "fig12"))
from extract import BM, ROOT, match, missed_second, pad, read_fixels  # noqa: E402

S, tag, c, h, meths = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")], int(sys.argv[4]), sys.argv[5].split(",")
j0 = 87
R = ROOT / "data_v14" / S / "ref"
aff = nib.load(str(R / "wm_mask_fa02.nii.gz")).affine
fa = np.nan_to_num(nib.load(str(R / "dti/fa.nii.gz")).get_fdata()).astype(np.float32)
I = np.arange(c[0] - h, c[0] + h + 1); K = np.arange(c[1] - h, c[1] + h + 1)
vox = np.array([(i, j0, k) for i in I for k in K])
rc = BM / "fiberscore/work" / S / "ref_fixels"
rc = rc if (rc / "index.nii").exists() else MP / "eval/work/ref_fixels" / S
rD, rA = pad(*read_fixels(rc), vox)
out = {"affine": aff, "centre": np.array(c), "h": h, "fa": fa[I[0]:I[-1] + 1, j0, K[0]:K[-1] + 1], "fa_slice": fa[:, j0, :],
       "reference_dirs": rD, "reference_afd": rA}
for m in meths:
    D, A = pad(*read_fixels(MP / "eval/work" / S / "sp6" / m / "f2f_refit_default"), vox)
    mi, _ = match(rD, rA > 0, D, A > 0)
    used = np.zeros_like(A, bool)
    for v, f_ in zip(*np.nonzero(mi >= 0)):
        used[v, mi[v, f_]] = True
    miss, _ = missed_second(rD, rA, D, A)
    out[f"{m}_dirs"], out[f"{m}_afd"], out[f"{m}_false"], out[f"{m}_missed"] = D, A, (A > 0) & ~used, np.asarray(miss)
np.savez(Path(os.environ["FIGS_WORK"]) / "work" / f"fx2d_{S}_{tag}.npz", **out)
print(tag, {m: (int(out[f"{m}_false"].sum()), int(out[f"{m}_missed"].sum())) for m in meths})
