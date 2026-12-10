"""Step 3. Stage one subject for LobeINR and the baselines, in the HCP paper's layout.

1. Writes work/<sub>/input/test_dwi.{nii.gz,bval,bvec}: the 56 test volumes taken from the reference chain
   (work/<sub>/ref/, b0 dropped). They are only read by the scorer, never by a fit.
2. Calls midl_paper/data/stage.py (unchanged) -> work/<sub>/staged/ss1000/ with dwmri.*, masks, index files and the
   dhollander responses on b0 + train.
Usage: $PY scripts/03_stage.py sub-XXXXX [...]   or  --pilot
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

L = Path(os.environ["L"])
W = Path(os.environ["W"])  # experiment: output root from env.sh
MP = Path(__file__).resolve().parents[2]
ri = lambda p: [int(x) for x in Path(p).read_text().replace("\n", ",").split(",") if x.strip()]  # noqa: E731

subs = sys.argv[1:]
if subs == ["--pilot"]:
    subs = [s["id"] for s in json.loads((L / "config/pilot_subjects.json").read_text())["subjects"]]
for s in subs:
    inp, ref = W / s / "input", W / s / "ref"
    ref_ix, test_ix = ri(ref / "ref_indices.txt"), ri(ref / "test_indices.txt")
    keep = [ref_ix.index(i) for i in test_ix]
    rimg = nib.load(str(ref / "dwi.nii.gz"))
    iimg = nib.load(str(inp / "dwi.nii.gz"))
    assert np.allclose(rimg.affine, iimg.affine, atol=1e-4) and rimg.shape[:3] == iimg.shape[:3], s
    d = np.asarray(rimg.dataobj, dtype=np.float32)[..., keep]
    nib.save(nib.Nifti1Image(d, rimg.affine), str(inp / "test_dwi.nii.gz"))
    np.savetxt(inp / "test_dwi.bval", np.loadtxt(ref / "dwi.bval", ndmin=1)[keep][None], fmt="%g")
    np.savetxt(inp / "test_dwi.bvec", np.loadtxt(ref / "dwi.bvec", ndmin=2)[:, keep], fmt="%.8f")
    subprocess.run([sys.executable, str(MP / "data/stage.py"), str(inp), str(W / s / "staged/ss1000"), "ss1000"],
                   check=True)
