"""P0: MSMT-CSD of the measured volumes only (b0 + train + val), no angular super-resolution.

dwi2response dhollander on b0 + train + val inside mask_full -> dwi2fod msmt_csd -lmax L,0,0 at L = 8 and, when the
measured DW volume count cannot support 45 WM coefficients, also at the highest feasible even L (n_coef(L) <= n_DW).
Writes results_v14/<S>/<split>/P0/: wmfod.nii.gz (lmax 8, tournier07, scanner frame), wmfod_lmax<L>.nii.gz (feasible
order, zero-padded to 45 coefs), predicted_full.nii.gz (+bval/bvec; S = sum_t FOD_t (*) R_t at every direction, lmax 8
fit, same convention as baselines_v9/msmt_csd.py), {wm,gm,csf}.txt and baseline_info.json.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "shared/sparse_bench"))
sys.path.insert(0, str(ROOT / "methods/baselines/msmt_csd"))

from common import save_raw_prediction, write_json  # noqa: E402
from msmt_csd import TISSUES, convolve_predict, load_nii, read_response, run  # noqa: E402
from sb_common import load_subject_tag  # noqa: E402


def ncoef(L: int) -> int:
    return (L + 1) * (L + 2) // 2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--nthreads", type=int, default=8)
    ap.add_argument("--vols", choices=["btv", "bt"], default="btv",
                    help="btv = b0 + train + val (P0); bt = b0 + train (msmt_csd stand-in on single-shell splits)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    out = a.out
    if (out / "predicted_full.nii.gz").exists() and not a.force:
        print("exists, skipping")
        return
    t0 = time.time()
    subj = load_subject_tag(a.data_dir, a.tag)
    m = subj.mask
    meas = np.sort(np.concatenate([subj.train_idx, subj.val_idx])) if a.vols == "btv" else np.sort(subj.train_idx)
    # MSMT-CSD separates n_b_values tissues: single-shell data supports WM + CSF only
    tis = TISSUES if len(subj.shells) >= 2 else ("wm", "csf")
    keep = np.concatenate([subj.b0_idx, meas])
    n_dw = len(meas)
    feas = max(L for L in (2, 4, 6, 8) if ncoef(L) <= n_dw)
    nt = ["-nthreads", str(a.nthreads), "-quiet", "-force"]
    out.mkdir(parents=True, exist_ok=True)
    info = {"method": "P0" if a.vols == "btv" else "msmt_csd (single-shell, WM lmax 8)", "tissues": list(tis),
            "inputs": ("b0 + train + val" if a.vols == "btv" else "b0 + train") + " volumes; responses from the same volumes",
            "n_b0": int(len(subj.b0_idx)), "n_dw_measured": int(n_dw), "lmax_feasible": feas}
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        d = subj.data_dir
        run(["mrinfo", d / "dwmri.nii.gz", "-fslgrad", d / "dwmri.bvec", d / "dwmri.bval",
             "-export_grad_mrtrix", td / "grad.b", "-quiet", "-force"])
        grad = np.loadtxt(td / "grad.b", comments="#")
        run(["mrconvert", d / "dwmri.nii.gz", td / "in.mif", "-fslgrad", d / "dwmri.bvec", d / "dwmri.bval",
             "-coord", "3", ",".join(map(str, keep)), *nt])
        run(["dwi2response", "dhollander", td / "in.mif", *(out / f"{t}.txt" for t in TISSUES),
             "-mask", d / "mask_full.nii.gz", *nt])
        resps, rshells = {}, None
        for t in tis:
            resps[t], hdr = read_response(out / f"{t}.txt")
            rshells = rshells or hdr
        rshells = rshells or sorted({0.0} | {float(s) for s in subj.shells})
        info["responses"] = {t: resps[t].tolist() for t in tis}
        info["response_shells"] = rshells
        for L in sorted({8, feas}, reverse=True):
            p = td / f"L{L}"
            p.mkdir()
            ts = time.time()
            pairs = [x for t in tis for x in (out / f"{t}.txt", p / f"{t}.mif")]
            run(["dwi2fod", "msmt_csd", td / "in.mif", *pairs, "-lmax", ",".join([str(L)] + ["0"] * (len(tis) - 1)),
                 "-mask", d / "mask_full.nii.gz", *nt])
            for t in tis:
                run(["mrconvert", p / f"{t}.mif", p / f"{t}.nii", *nt])
            info[f"dwi2fod_seconds_lmax{L}"] = time.time() - ts
            wm = nib.load(str(p / "wm.nii"))
            f = np.asarray(wm.dataobj, np.float32)
            if f.shape[-1] < 45:
                f = np.concatenate([f, np.zeros(f.shape[:-1] + (45 - f.shape[-1],), np.float32)], -1)
            nib.save(nib.Nifti1Image(f, wm.affine), str(out / ("wmfod.nii.gz" if L == 8 else f"wmfod_lmax{L}.nii.gz")))
        p = td / "L8"
        fods = {t: load_nii(p / f"{t}.nii")[m].reshape(int(m.sum()), -1).astype(np.float64) for t in tis}
        diff = subj.diff_idx
        S = convolve_predict(fods, resps, rshells, grad[diff, 3], grad[diff, :3])
        save_raw_prediction(subj, (S / subj.b0_safe[m][:, None]).astype(np.float32), out)
    info["seconds"] = time.time() - t0
    write_json(info, out / "baseline_info.json")
    print(f"P0 done: n_dw {n_dw}, lmax feasible {feas}, {info['seconds']:.0f}s")


if __name__ == "__main__":
    main()
