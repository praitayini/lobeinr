"""midl_paper/prequal/signal_mask.py rule with the preprocessed split's b0 (this rerun has no input/std):
mask_input_std AND input/<tag> mean b0 >= 0.1 x its brain median AND ref shfit b0_mean >= 0.1 x its brain median.
Usage: signal_mask.py <S> <out_dir> [tag=sp6]"""
import json
import os
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

S, out = sys.argv[1], Path(sys.argv[2])
tag = sys.argv[3] if len(sys.argv) > 3 else "sp6"
D = Path(os.environ["DATA_ROOT"]) / "data_v14" / S
out.mkdir(parents=True, exist_ok=True)
mi = nib.load(str(D / "ref/mask_input_std.nii.gz"))
m = mi.get_fdata() > 0
dw = np.asarray(nib.load(str(D / f"input/{tag}/dwi.nii.gz")).dataobj, dtype=np.float32)
b = np.loadtxt(D / f"input/{tag}/dwi.bval")
ib0 = dw[..., b < 50].mean(-1)
rb0 = np.asarray(nib.load(str(D / "ref/shfit/b0_mean.nii.gz")).dataobj, dtype=np.float32)
ti, tr = 0.1 * float(np.median(ib0[m])), 0.1 * float(np.median(rb0[m]))
s = m & (ib0 >= ti) & (rb0 >= tr)
nib.save(nib.Nifti1Image(s.astype(np.uint8), mi.affine), str(out / "signal_mask.nii.gz"))
info = {"rule": f"mask_input_std AND input/{tag} mean b0 >= 0.1 x its brain median AND ref b0 >= 0.1 x its brain median",
        "thr_input_b0": ti, "thr_ref_b0": tr, "n_mask_input_std": int(m.sum()), "n_signal_mask": int(s.sum())}
(out / "signal_mask.json").write_text(json.dumps(info, indent=1))
print(info)
