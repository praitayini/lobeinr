"""Write the PreQual INPUTS (+ config.csv) of ONE leak-free chain for one HCP subject.

input chain <tag> (what a user with the sparse scan has):
  scan 1  dir95_LR_<tag>  raw dir95_LR volumes splits/<tag>/input_indices.txt (b0 + train + val, in that order)   PE i+
  scan 2  dir95_RL_b0     the b0 volumes of dir95_RL (no diffusion weighting -> no direction information)        PE i-
ref chain (independent runs only):
  scan 1  dir96_LR (96 vols)   scan 2  dir97_LR (97 vols)   PE i+
  scan 3  dir96_RL_b0          scan 4  dir97_RL_b0          PE i-
HCP readout time 0.78 ms x (144 - 1) = 0.1115 s. LR = i+ and RL = i- (only the relative sign matters for topup).
Usage: make_inputs.py <raw_dir> <id> <chain_dir> input <tag> <split_dir>
       make_inputs.py <raw_dir> <id> <chain_dir> ref
"""
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

raw, sid, cdir, kind = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), sys.argv[4]
RT = 0.1115


def run(name):
    p = raw / f"{sid}_3T_DWI_{name}"
    return nib.load(f"{p}.nii.gz"), np.loadtxt(f"{p}.bval"), np.loadtxt(f"{p}.bvec")


def write(d: Path, name: str, img, vols, b, g):
    d.mkdir(parents=True, exist_ok=True)
    a = np.asarray(img.dataobj)[..., vols]
    nib.save(nib.Nifti1Image(a, img.affine, img.header.copy()), str(d / f"{name}.nii.gz"))
    np.savetxt(d / f"{name}.bval", b[vols][None], fmt="%g")
    np.savetxt(d / f"{name}.bvec", g[:, vols], fmt="%.14g")
    return d / name


def b0s(b):
    return np.where(b < 50)[0]


D = cdir / "INPUTS"
if kind == "input":
    tag, spl = sys.argv[5], Path(sys.argv[6])
    inp = [int(x) for x in (spl / "input_indices.txt").read_text().strip().split(",")]
    img, b, g = run("dir95_LR")
    p1 = write(D, f"dir95_LR_{tag}", img, np.array(inp), b, g)
    img, b, g = run("dir95_RL")
    p2 = write(D, "dir95_RL_b0", img, b0s(b), b, g)
    rows = [f"dir95_LR_{tag},{p1},+,{RT}", f"dir95_RL_b0,{p2},-,{RT}"]
elif kind == "ref":
    rows = []
    for r in ("dir96_LR", "dir97_LR"):
        img, b, g = run(r)
        rows.append(f"{r},{write(D, r, img, np.arange(len(b)), b, g)},+,{RT}")
    for r in ("dir96_RL", "dir97_RL"):
        img, b, g = run(r)
        rows.append(f"{r}_b0,{write(D, r + '_b0', img, b0s(b), b, g)},-,{RT}")
else:
    raise SystemExit(f"unknown chain kind {kind}")
(D / "config.csv").write_text("\n".join(rows) + "\n")
print("wrote", D)
