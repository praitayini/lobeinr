"""MSMT-CSD (multi-shell) / SS3T-CSD (single-shell) signal-prediction baselines, inputs = b0 + TRAIN volumes only.

--algo ss3t: the same pipeline with MRtrix3Tissue `ss3t_csd_beta1` (ext/ss3t, run on the installed MRtrix3 Python
library) in place of dwi2fod msmt_csd, WM response truncated to lmax 8 (SS3T's minimum); it has no
-predicted_signal output, so the convolution check is the one done for MSMT-CSD. Output dir ss3t_csd.

  dwi2response dhollander (WM/GM/CSF) on b0 + train  ->  dwi2fod msmt_csd -lmax L,0,0 (WM lmax L chosen from
  --wm-lmax by VALIDATION-direction MSE over mask_full; GM/CSF isotropic)  ->  signal at every direction g of every
  shell b:
      S(g, b) = sum_tissue sum_l sqrt(4 pi / (2l+1)) R_tissue,l(b) sum_m F_tissue,lm Y_lm(g)
  in the MRtrix tournier07 SH basis (DIPY real_sh_tournier, legacy=False) with directions in the MRtrix scanner frame
  (taken from MRtrix's own -fslgrad import of the full gradient table, as sparse_bench mrtrix_csd does for sh2amp).
  Verified per run: the numpy prediction at the TRAINING directions must equal dwi2fod's own -predicted_signal
  (max relative difference recorded in baseline_info.json; the run aborts if > 1e-3).
Output: results_v8/<subject>/<tag>/msmt_csd/predicted_full.nii.gz (standard raw format, attenuation = S / max(mean
measured b0, 50) clipped to [0, 1]); also wmfod.nii.gz (tournier07, scanner frame; the method's own WM fODF),
{wm,gm,csf}.txt responses and baseline_info.json.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import nibabel as nib
import numpy as np

ROOT = Path(os.environ["ANGULAR_SR"])
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "shared/sparse_bench"))

from common import attenuation, save_raw_prediction, write_json  # noqa: E402
from sb_common import load_subject_tag  # noqa: E402

from dipy.reconst.shm import real_sh_tournier  # noqa: E402

TISSUES = ("wm", "gm", "csf")
SS3T = Path(__file__).resolve().parent / "ext/ss3t/bin/ss3t_csd_beta1"


def run(cmd: list) -> None:
    subprocess.run([str(c) for c in cmd], check=True)


def read_response(path: Path) -> tuple[np.ndarray, list[float] | None]:
    """MRtrix response file -> (n_shells, n_l) zonal coefficients and the 'Shells' header if present."""
    shells = None
    for line in path.read_text().splitlines():
        m = re.match(r"#\s*Shells:\s*(.*)", line)
        if m:
            shells = [float(x) for x in m.group(1).replace(",", " ").split()]
    return np.loadtxt(path, comments="#", ndmin=2), shells  # isotropic responses: one column, one row per shell


def sh_basis(dirs: np.ndarray, lmax: int) -> np.ndarray:
    u = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
    theta = np.arccos(np.clip(u[:, 2], -1, 1))
    phi = np.arctan2(u[:, 1], u[:, 0])
    return real_sh_tournier(lmax, theta, phi, legacy=False)[0]  # (n_dirs, n_coef)


def convolve_predict(fods: dict, resps: dict, resp_shells: list[float], bvals: np.ndarray, dirs: np.ndarray) -> np.ndarray:
    """fods[t]: (V, n_coef_t) tournier07; resps[t]: (n_shells, n_l). Returns (V, n_dirs) signal."""
    out = np.zeros((next(iter(fods.values())).shape[0], len(bvals)), np.float64)
    rs = np.asarray(resp_shells)
    for j in range(len(bvals)):
        si = int(np.argmin(np.abs(rs - bvals[j])))
        assert abs(rs[si] - bvals[j]) < 100, (rs, bvals[j])
    for t, F in fods.items():
        ncoef = F.shape[1]
        lmax = int(round((np.sqrt(8 * ncoef + 1) - 3) / 2))
        B = sh_basis(dirs, lmax) if lmax > 0 else np.full((len(dirs), 1), 1 / np.sqrt(4 * np.pi))
        lvec = np.concatenate([[l] * (2 * l + 1) for l in range(0, lmax + 1, 2)])
        R = resps[t]
        for si, b in enumerate(rs):
            cols = np.where(np.abs(bvals - b) < 100)[0]
            if len(cols) == 0:
                continue
            rl = np.array([R[si, l // 2] if l // 2 < R.shape[1] else 0.0 for l in lvec])
            k = rl * np.sqrt(4 * np.pi / (2 * lvec + 1))
            out[:, cols] += (F * k) @ B[cols].T
    return out


def load_nii(p: Path) -> np.ndarray:
    return np.asarray(nib.load(str(p)).dataobj, dtype=np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", type=Path, help="default results_v8/<subject>/<tag>/msmt_csd")
    ap.add_argument("--wm-lmax", type=int, nargs="+", default=[4, 6, 8])
    ap.add_argument("--nthreads", type=int, default=16)
    ap.add_argument("--algo", choices=["msmt", "ss3t"], default="msmt")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    name = "msmt_csd" if args.algo == "msmt" else "ss3t_csd"
    if args.algo == "ss3t":
        args.wm_lmax = [8]
    out = args.out or ROOT / "results_v8" / args.subject / args.tag / name
    if (out / "predicted_full.nii.gz").exists() and not args.force:
        print(f"{out}/predicted_full.nii.gz exists, skipping")
        return
    t0 = time.time()
    subj = load_subject_tag(args.subject, args.tag)
    d = subj.data_dir
    m = subj.mask
    nt = ["-nthreads", str(args.nthreads), "-quiet", "-force"]
    mask = d / "mask_full.nii.gz"
    tr, va = subj.train_idx, subj.val_idx
    print(f"{args.subject}/{args.tag}: {len(subj.b0_idx)} b0, train/val/test {len(tr)}/{len(va)}/{len(subj.test_idx)}, "
          f"train dirs per shell {[len(subj.shell_vols(s, tr)) for s in subj.shells]}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    info: dict = {"method": name, "subject": args.subject, "tag": args.tag,
                  "inputs": "b0 + train volumes only (val used only to choose WM lmax)"}
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        run(["mrinfo", d / "dwmri.nii.gz", "-fslgrad", d / "dwmri.bvec", d / "dwmri.bval",
             "-export_grad_mrtrix", td / "grad.b", "-quiet", "-force"])
        grad = np.loadtxt(td / "grad.b", comments="#")  # scanner frame, (N, 4)
        keep = np.concatenate([subj.b0_idx, tr])
        nib.save(nib.Nifti1Image(subj.data[..., keep], subj.img.affine), str(td / "in.nii.gz"))
        np.savetxt(td / "in.bval", subj.bvals[keep][None], fmt="%g")
        np.savetxt(td / "in.bvec", subj.bvecs[keep].T, fmt="%.8f")
        run(["mrconvert", td / "in.nii.gz", td / "in.mif", "-fslgrad", td / "in.bvec", td / "in.bval", *nt])
        gin = np.loadtxt(td / "grad.b", comments="#")[keep]
        run(["mrinfo", td / "in.mif", "-export_grad_mrtrix", td / "gin.b", "-quiet", "-force"])
        gin_mr = np.loadtxt(td / "gin.b", comments="#")
        frame_diff = float(np.abs(gin_mr[:, :3] - gin[:, :3]).max())
        assert frame_diff < 1e-3, f"subset gradient frame differs from full import: {frame_diff}"
        run(["dwi2response", "dhollander", td / "in.mif", *(out / f"{t}.txt" for t in TISSUES), "-mask", mask,
             "-voxels", out / "response_voxels.nii.gz", *nt])
        resps, rshells = {}, None
        for t in TISSUES:
            resps[t], sh_hdr = read_response(out / f"{t}.txt")
            rshells = rshells or sh_hdr
        if rshells is None:
            rshells = sorted({0.0} | {float(s) for s in subj.shells})
        info["response_shells"] = rshells
        info["responses"] = {t: resps[t].tolist() for t in TISSUES}
        print("  responses (rows = shells", rshells, "):", {t: np.round(resps[t], 1).tolist() for t in TISSUES}, flush=True)

        b0s = subj.b0_safe[m]
        Gva = attenuation(subj.data, subj.b0_safe, va)[m]
        gva = grad[va]
        val_mse, fits = {}, {}
        for L in args.wm_lmax:
            p = td / f"L{L}"
            p.mkdir()
            if args.algo == "msmt":
                run(["dwi2fod", "msmt_csd", td / "in.mif", out / "wm.txt", p / "wm.mif", out / "gm.txt", p / "gm.mif",
                     out / "csf.txt", p / "csf.mif", "-lmax", f"{L},0,0", "-mask", mask,
                     "-predicted_signal", p / "pred.mif", *nt])
            else:
                np.savetxt(p / "wm_trunc.txt", resps["wm"][:, :L // 2 + 1], fmt="%.6f")
                run([SS3T, td / "in.mif", p / "wm_trunc.txt", p / "wm.mif", out / "gm.txt", p / "gm.mif",
                     out / "csf.txt", p / "csf.mif", "-mask", mask, "-scratch", td, *nt])
            for t in TISSUES:
                run(["mrconvert", p / f"{t}.mif", p / f"{t}.nii.gz", *nt])
            fods = {t: load_nii(p / f"{t}.nii.gz")[m].reshape(int(m.sum()), -1).astype(np.float64) for t in TISSUES}
            mine = convolve_predict(fods, resps, rshells, gin[:, 3], gin[:, :3])
            rel = rel_rms = float("nan")
            if args.algo == "msmt":
                # check: numpy convolution at the training (input) directions == MRtrix's own predicted signal
                run(["mrconvert", p / "pred.mif", p / "pred.nii.gz", *nt])
                ref = load_nii(p / "pred.nii.gz")[m].astype(np.float64)
                rel = float(np.abs(mine - ref).max() / max(np.abs(ref).max(), 1e-9))
                rel_rms = float(np.sqrt(np.mean((mine - ref) ** 2)) / np.sqrt(np.mean(ref ** 2)))
                assert rel < 1e-3, f"numpy convolution != MRtrix predicted_signal (max rel diff {rel})"
            Gtr = attenuation(subj.data, subj.b0_safe, tr)[m]
            ntr = len(subj.b0_idx)
            tr_mse = float(np.mean((np.clip(mine[:, ntr:] / b0s[:, None], 0, 1) - Gtr) ** 2))
            pv = np.clip(convolve_predict(fods, resps, rshells, gva[:, 3], gva[:, :3]) / b0s[:, None], 0, 1)
            val_mse[L] = float(np.mean((pv - Gva) ** 2))
            fits[L] = {"train_psnr": float(10 * np.log10(1 / tr_mse)), "val_psnr": float(10 * np.log10(1 / val_mse[L])),
                       "check_max_rel_diff_vs_mrtrix_predicted_signal": rel, "check_rel_rms": rel_rms}
            print(f"  WM lmax {L}: train PSNR {fits[L]['train_psnr']:.2f}  val PSNR {fits[L]['val_psnr']:.2f}  "
                  f"(numpy vs MRtrix predicted_signal: max rel {rel:.1e}, rel rms {rel_rms:.1e})", flush=True)
        L = min(val_mse, key=val_mse.get)
        info.update(wm_lmax=L, wm_fod_coefs=int(fods["wm"].shape[1]), by_wm_lmax={str(k): v for k, v in fits.items()})
        p = td / f"L{L}"
        fods = {t: load_nii(p / f"{t}.nii.gz")[m].reshape(int(m.sum()), -1).astype(np.float64) for t in TISSUES}
        diff = subj.diff_idx
        S = convolve_predict(fods, resps, rshells, grad[diff, 3], grad[diff, :3])
        save_raw_prediction(subj, (S / b0s[:, None]).astype(np.float32), out)
        nib.save(nib.load(str(p / "wm.nii.gz")), str(out / "wmfod.nii.gz"))
        for t in ("gm", "csf"):
            nib.save(nib.load(str(p / f"{t}.nii.gz")), str(out / f"{t}.nii.gz"))
    info["seconds"] = time.time() - t0
    write_json(info, out / "baseline_info.json")
    print(f"  -> WM lmax {L}; wrote {out}/predicted_full.nii.gz [{info['seconds']:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
