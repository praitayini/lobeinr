"""Prebuild the scorer's reference-only caches with the scorer's own code (eval/score.py, data root swapped):
eval/work/ref_fixels/<S> (fod2fixel defaults of ref wmfod in ref WM) and eval/work/<S>/sharpref.npz (sharp-peak lobes,
every 3rd WM voxel; also read by the consensus-reference code). Usage: prebuild_ref_caches.py <S>"""
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib

S = sys.argv[1]
spec = importlib.util.spec_from_file_location("score", Path(__file__).resolve().parents[1] / "evaluation/score.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
R = m.DATA / "data_v14" / S / "ref"
mpath = R / "wm_mask_fa02.nii.gz"
job = SimpleNamespace(S=S, R=R, mpath=mpath, wm=nib.load(str(mpath)).get_fdata() > 0)
f = m.Job.ref_fixels(job)
analyse, CUT = m._diag()
sr = m.Job.sharp_ref(job, analyse, CUT)
print(S, "ref fixels", int(f["count"].sum()), "in", len(f["count"]), "WM voxels; sharpref crossings", int(sr["cross"].sum()),
      "weak", int(sr["weak"].sum()))
