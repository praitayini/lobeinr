"""[11x11 variant for the merged appendix maps figure: region11 window, whole window as the patch, -> qual_<S>_typical11.npz]
Extract inputs for the DIPY/FURY qualitative renders (run in torch_env): for the rule-selected window
(plots/work/region_<S>.json): refit fODF SH (scaled to the reference median WM l0, as for tracking) of the central 7x7
patch, and fod2fixel fixels of the 15x15 window with false-fixel / missed-second-fibre flags (plots/fig12/extract.py
definitions: match <= 25 deg; missed = ref >= 2 fixels and 2nd not found < 20 deg). Output plots/work/qual_<S>.npz.
Usage: qual_extract.py <S> <m1,m2,...>
"""
import json
import os
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

MP = Path(os.environ["MP"])
sys.path.insert(0, str(Path(__file__).resolve().parent / "fig12"))
from extract import BM, ROOT, match, missed_second, pad, read_fixels  # noqa: E402

S, meths = sys.argv[1], sys.argv[2].split(",")
reg = json.loads((Path(os.environ["FIGS_WORK"]) / "work" / os.environ.get("REGION", f"region11_{S}.json")).read_text())
TAG = sys.argv[3] if len(sys.argv) > 3 else ""          # "" = typical (rule-selected) window, "worst" = worst window
ci, j0, ck = reg["worst"]["patch_centre_ijk"] if TAG == "worst" else reg["centre_ijk"]
R = ROOT / "data_v14" / S / "ref"
wimg = nib.load(str(R / "wm_mask_fa02.nii.gz"))
wm, aff = wimg.get_fdata() > 0, wimg.affine
fa = np.nan_to_num(nib.load(str(R / "dti/fa.nii.gz")).get_fdata()).astype(np.float32)
H, h = 5, 5
I = np.arange(ci - H, ci + H + 1); K = np.arange(ck - H, ck + H + 1)
vox = np.array([(i, j0, k) for i in I for k in K])            # 15x15, i-major
pI = np.arange(ci - h, ci + h + 1); pK = np.arange(ck - h, ck + h + 1)
pvox = np.array([(i, j0, k) for i in pI for k in pK])          # 7x7
out = {"affine": aff, "centre": np.array([ci, j0, ck]), "fa_win": fa[I[0]:I[-1] + 1, j0, K[0]:K[-1] + 1],
       "fa_patch": fa[pI[0]:pI[-1] + 1, j0, pK[0]:pK[-1] + 1], "wm_patch": wm[pvox[:, 0], pvox[:, 1], pvox[:, 2]]}
brain = nib.load(str(R / "mask_input_std.nii.gz")).get_fdata()[:, j0, :] > 0
out["slice_brain"], out["slice_fa"] = brain, fa[:, j0, :]
out["slice_ref_sh"] = np.asarray(nib.load(str(R / "fod/wmfod.nii.gz")).dataobj[:, j0, :, :45], np.float32)   # whole-slice overview
rc = BM / "fiberscore/work" / S / "ref_fixels"
rc = rc if (rc / "index.nii").exists() else MP / "eval/work/ref_fixels" / S
rD, rA = pad(*read_fixels(rc), vox)
out["reference_dirs"], out["reference_afd"] = rD, rA
ref_med, counts = None, {}
for m in ["reference"] + meths:
    f = R / "fod/wmfod.nii.gz" if m == "reference" else MP / "eval/work" / S / "sp6" / m / "refit_brain/fod.nii.gz"
    vol = np.asarray(nib.load(str(f)).dataobj, np.float32)
    med = float(np.median(vol[..., 0][wm]))
    ref_med = med if m == "reference" else ref_med
    out[f"{m}_sh"] = vol[pvox[:, 0], pvox[:, 1], pvox[:, 2], :45] * (ref_med / med)
    del vol
    if m == "reference":
        continue
    D, A = pad(*read_fixels(MP / "eval/work" / S / "sp6" / m / "f2f_refit_default"), vox)
    mi, _ = match(rD, rA > 0, D, A > 0)
    used = np.zeros_like(A, bool)
    for v, f_ in zip(*np.nonzero(mi >= 0)):
        used[v, mi[v, f_]] = True
    false = (A > 0) & ~used
    miss, cross = missed_second(rD, rA, D, A)
    out[f"{m}_dirs"], out[f"{m}_afd"], out[f"{m}_false"], out[f"{m}_missed"] = D, A, false, miss
    inp = np.isin(np.arange(len(vox)), [n for n, (i, _, k) in enumerate(vox) if abs(i - ci) <= h and abs(k - ck) <= h])
    counts[m] = {"window_false": int(false.sum()), "window_missed": int(miss.sum()),
                 "patch_false": int(false[inp].sum()), "patch_missed": int(miss[inp].sum())}
sfx = os.environ.get("QSFX", "_typical11")
np.savez(Path(os.environ["FIGS_WORK"]) / "work" / f"qual_{S}{sfx}.npz", **out)
(Path(os.environ["FIGS_WORK"]) / "work" / f"qual_{S}{sfx}.json").write_text(json.dumps({"region_centre_ijk": [int(ci), int(j0), int(ck)], "tag": TAG or "typical", "half_window": H, "half_patch": h, "counts": counts}, indent=1))
print(json.dumps(counts))
