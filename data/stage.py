"""Stage a data_v14-layout input dir for training (baselines_v14/stage.py stage_v14, unchanged) + dhollander responses on
b0 + train (same commands as needlet_v14/stage_n4.sh). Used for new subjects (no needlet_v14/staged_n4 entry).
Usage: stage.py <input_dir> <out_dir> <tag>"""
import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

src, d, T = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
d.mkdir(parents=True, exist_ok=True)
spec = importlib.util.spec_from_file_location("stage", Path(__file__).resolve().parents[1] / "shared/baselines_v14/stage.py")
st = importlib.util.module_from_spec(spec)
spec.loader.exec_module(st)
st.stage_v14(src, d, T)
ri = lambda p: [int(x) for x in p.read_text().replace("\n", ",").split(",") if x.strip()]  # noqa: E731
bv = np.loadtxt(d / "dwmri.bval")
vols = sorted(set(np.where(bv < 50)[0].tolist()) | set(ri(d / f"train_indices_{T}.txt")))
assert not set(vols) & set(ri(d / f"test_indices_{T}.txt"))
with tempfile.TemporaryDirectory() as td:
    subprocess.run(["mrconvert", d / "dwmri.nii.gz", f"{td}/bt.mif", "-fslgrad", d / "dwmri.bvec", d / "dwmri.bval",
                    "-coord", "3", ",".join(map(str, vols)), "-quiet", "-force"], check=True)
    subprocess.run(["dwi2response", "dhollander", f"{td}/bt.mif", d / "wm.txt", d / "gm.txt", d / "csf.txt",
                    "-mask", d / "mask_full.nii.gz", "-quiet", "-force", "-nthreads", "4"], check=True)
print("staged", d)
