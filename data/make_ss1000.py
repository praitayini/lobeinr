"""Single-shell b=1000 setting "ss1000", derived from a subject's sp6 input (no new preprocessing).

Input  data_v14/<S>/input/sp6 (PreQual'd b0 + sp6 train + val of dir95, plus the aligned raw test volumes).
Output data/<S>/input/ss1000/   same layout as a data_v14 input dir (score_v14 --layout v14 reads it):
         dwi.{nii.gz,bval,bvec,b}       b0 + b1000 train + val volumes of sp6 (input order kept)
         test_dwi.{nii.gz,bval,bvec,b}  b1000 test volumes of sp6
         {input,train,val,test}_indices.txt (raw dir95 indices), excluded_indices.txt (all b2000 / b3000 volumes)
         mask.nii.gz, sigma.nii.gz, b0_mean.nii.gz -> symlinks into the sp6 input
       data/<S>/staged/ss1000/  baselines_v14 stage_v14() layout (dwmri.* raw order, *_indices_ss1000.txt) + dhollander
                                responses on b0 + train (same as needlet_v14/stage_n4.sh).
So ss1000 = 6 train + 2 val directions at b=1000 + 6 b0, test = the remaining b=1000 directions of sp6.
Caveat (README): the input volumes were denoised / eddy-corrected together with the sp6 b1000 + b2000 inputs, so the
single-shell input is slightly cleaner than a true single-shell acquisition. Test volumes never enter preprocessing.
Usage: make_ss1000.py <S>
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np

ROOT = Path(os.environ["ANGULAR_SR"])
MP = Path(os.environ["MP"])
SHELL, TOL = 1000, 100


def ri(p: Path) -> list[int]:
    return [int(x) for x in p.read_text().replace("\n", ",").split(",") if x.strip()]


def wi(p: Path, ix) -> None:
    p.write_text(",".join(str(int(i)) for i in ix) + "\n")


def subset(src: Path, stem: str, keep: np.ndarray, dst: Path) -> None:
    img = nib.load(str(src / f"{stem}.nii.gz"))
    a = np.asarray(img.dataobj, dtype=np.float32)
    a = a if a.ndim == 4 else a[..., None]
    h = img.header.copy()
    h.set_data_dtype(np.float32)
    h["scl_slope"], h["scl_inter"] = np.nan, np.nan
    nib.save(nib.Nifti1Image(a[..., keep], img.affine, h), str(dst / f"{stem}.nii.gz"))
    b = np.loadtxt(src / f"{stem}.bval", ndmin=1)
    np.savetxt(dst / f"{stem}.bval", b[keep][None], fmt="%g")
    g = np.loadtxt(src / f"{stem}.bvec", ndmin=2)
    np.savetxt(dst / f"{stem}.bvec", g[:, keep], fmt="%.8f")
    if (src / f"{stem}.b").exists():
        tb = np.loadtxt(src / f"{stem}.b", comments="#", ndmin=2)
        np.savetxt(dst / f"{stem}.b", tb[keep], fmt="%.8f")


def main() -> None:
    S = sys.argv[1]
    src = ROOT / "data_v14" / S / "input/sp6"
    out = MP / "data" / S / "input/ss1000"
    st = MP / "data" / S / "staged/ss1000"
    if (st / "csf.txt").exists():
        print("exists", st)
        return
    out.mkdir(parents=True, exist_ok=True)
    st.mkdir(parents=True, exist_ok=True)
    inp, test = ri(src / "input_indices.txt"), ri(src / "test_indices.txt")
    tr, va = set(ri(src / "train_indices.txt")), set(ri(src / "val_indices.txt"))
    bi, bt = np.loadtxt(src / "dwi.bval"), np.loadtxt(src / "test_dwi.bval", ndmin=1)
    is3 = lambda b: abs(b - SHELL) < TOL  # noqa: E731
    keep_in = np.array([k for k, r in enumerate(inp) if bi[k] < 50 or (is3(bi[k]) and (r in tr or r in va))])
    keep_te = np.array([k for k in range(len(test)) if is3(bt[k])])
    subset(src, "dwi", keep_in, out)
    subset(src, "test_dwi", keep_te, out)
    new_in = [inp[k] for k in keep_in]
    new_te = [test[k] for k in keep_te]
    wi(out / "input_indices.txt", new_in)
    wi(out / "test_indices.txt", new_te)
    wi(out / "train_indices.txt", sorted(r for r in new_in if r in tr))
    wi(out / "val_indices.txt", sorted(r for r in new_in if r in va))
    wi(out / "excluded_indices.txt", sorted(set(range(95)) - set(new_in) - set(new_te)))
    for f in ("mask.nii.gz", "sigma.nii.gz", "b0_mean.nii.gz", "bias_field.nii.gz"):
        if (out / f).is_symlink() or (out / f).exists():
            (out / f).unlink()
        os.symlink(src / f, out / f)
    (out / "source.json").write_text(json.dumps({"from": str(src), "shell": SHELL, "n_input": len(new_in),
                                                 "n_train": len(tr & set(new_in)), "n_val": len(va & set(new_in)),
                                                 "n_test": len(new_te)}, indent=1))
    spec = importlib.util.spec_from_file_location("stage", Path(os.environ["LOBEINR_REPO"]) / "shared/baselines_v14/stage.py")
    stg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stg)
    stg.stage_v14(out, st, "ss1000")
    d = st
    bv = np.loadtxt(d / "dwmri.bval")
    vols = sorted(set(np.where(bv < 50)[0].tolist()) | set(ri(d / "train_indices_ss1000.txt")))
    assert not set(vols) & set(ri(d / "test_indices_ss1000.txt"))
    with tempfile.TemporaryDirectory() as td:
        subprocess.run(["mrconvert", d / "dwmri.nii.gz", f"{td}/bt.mif", "-fslgrad", d / "dwmri.bvec", d / "dwmri.bval",
                        "-coord", "3", ",".join(map(str, vols)), "-quiet", "-force"], check=True)
        subprocess.run(["dwi2response", "dhollander", f"{td}/bt.mif", d / "wm.txt", d / "gm.txt", d / "csf.txt",
                        "-mask", d / "mask_full.nii.gz", "-quiet", "-force", "-nthreads", "4"], check=True)
    print("staged", st, "input", len(new_in), "test", len(new_te))


if __name__ == "__main__":
    main()
