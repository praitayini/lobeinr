"""Native (ARM) PreQual v1.0.8 chain: the steps and commands of the container's dtiQA_v7 code (run_dtiQA.py,
preproc.py, utils.py, stats.py), run with the host's FSL / MRtrix3 / ANTs instead of the x86 container.

PreQual v1.0.8 DEFAULTS only (run_dtiQA.py argparse): --denoise on, --degibbs off, --rician off, --prenormalize on,
topup with ALL b0s (--topup_first_b0s_only not set), --eddy_mask on, --eddy_bval_scale off, no extra topup/eddy args,
--postnormalize off, --correct_bias off (no N4), --improbable_mask off, --bval_threshold 50.
Per scan (PreQual order): sform -> bval threshold + bvec check -> dwidenoise (MP-PCA, per scan, -noise) ->
prenormalize (histogram-intersection gain of each scan's mean b0 in its bet mask, relative to scan 1, PreQual
utils._calc_gain) -> merge -> topup on ALL b0s (SUPPLEMENTAL/topup.cnf) -> eddy --repol --cnr_maps --topup
(mask = bet -f 0.25 -R of the mean topup-corrected b0) -> PREPROCESSED/dwmri + mask (bet -f 0.25 -R of the mean b0),
plus a per-scan split of PREPROCESSED (file bookkeeping only, as --split_outputs) -> dwi2tensor + FA/MD/AD/RD/V1 ->
dwigradcheck (QC only; PreQual does not apply it).
Not exact: eddy_cuda instead of PreQual's default eddy_openmp (same eddy model and options, GPU build), and
topup --nthr (multi-threaded topup).

Usage: prequal_native.py --config config.csv --out DIR [--threads 8] [--pe-axis i]
config.csv rows: name,prefix,pe_sign,readout_time   (prefix + .nii.gz/.bval/.bvec; pe_sign + or -)
Every command is appended to DIR/commands.log; DIR/prequal_qc.json collects gains, motion, outliers, gradcheck.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.optimize import fmin

HERE = Path(__file__).resolve().parent
BVAL_THR = 50


class Chain:
    def __init__(self, out: Path, threads: int):
        self.out, self.T = out, threads
        out.mkdir(parents=True, exist_ok=True)
        self.log = out / "commands.log"
        self.qc: dict = {}
        qp = out / "prequal_qc.json"
        if qp.exists():
            self.qc = json.loads(qp.read_text())

    def sh(self, cmd: list, env: dict | None = None):
        cmd = [str(c) for c in cmd]
        with open(self.log, "a") as f:
            f.write(f"[{time.strftime('%F %T')}] {' '.join(cmd)}\n")
        subprocess.run(cmd, check=True, env=dict(os.environ, **(env or {})))

    def step(self, msg: str):
        print(f"[{time.strftime('%F %T')}] {self.out.name}: {msg}", flush=True)
        with open(self.log, "a") as f:
            f.write(f"# [{time.strftime('%F %T')}] {msg}\n")

    def save_qc(self):
        (self.out / "prequal_qc.json").write_text(json.dumps(self.qc, indent=1))


def load4(p: Path):
    img = nib.load(str(p))
    a = np.asarray(img.dataobj, dtype=np.float32)
    return (a[..., None] if a.ndim == 3 else a), img


def save(a: np.ndarray, aff: np.ndarray, p: Path):
    nib.save(nib.Nifti1Image(a.astype(np.float32), aff), str(p))


# ---------------------------------------------------------------- PreQual utils, verbatim logic
def _hi_loss(hist_ref, hist_in):
    return -np.sum(np.minimum(hist_ref, hist_in))


def _err(gain, img_ref, img_in):
    img_in_gained = img_in * gain
    common_max_intensity = np.amax((np.amax(img_ref), np.amax(img_in_gained)))
    bins = np.linspace(0, common_max_intensity, 1000)
    hist_ref, _ = np.histogram(img_ref, bins=bins)
    hist_in_gained, _ = np.histogram(img_in_gained, bins=bins)
    return _hi_loss(hist_ref, hist_in_gained)


def _calc_gain(img_ref, img_in):
    gain_inits = np.linspace(0.5, 1.5, 10)
    gains = np.zeros(len(gain_inits))
    errors = np.zeros(len(gain_inits))
    for i in range(len(gain_inits)):
        gain, error, _, _, _ = fmin(_err, gain_inits[i], args=(img_ref, img_in), full_output=True, disp=False)
        gains[i] = gain[0]
        errors[i] = error
    return gains[np.argmin(errors)]


def bet_mask(c: Chain, img3: Path, out_mask: Path):
    tmp = out_mask.parent / f"bet_{os.getpid()}"
    c.sh(["bet", img3, tmp, "-f", "0.25", "-m", "-n", "-R"])
    shutil.move(f"{tmp}_mask.nii.gz", out_mask)


def mean_b0(dwi: Path, bval: Path, out: Path) -> Path:
    a, img = load4(dwi)
    b = np.atleast_1d(np.loadtxt(bval))
    save(a[..., b == 0].mean(-1), img.affine, out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--pe-axis", default="i")
    a = ap.parse_args()
    c = Chain(a.out, a.threads)
    T = str(a.threads)
    scans = [dict(name=r[0], prefix=Path(r[1]), pe=r[2], rt=float(r[3])) for r in csv.reader(open(a.config)) if r and not r[0].startswith("#")]
    c.qc["scans"] = [{k: str(v) for k, v in s.items()} for s in scans]
    c.qc["options"] = {"denoise": "on (dwidenoise per scan)", "degibbs": "off", "rician": "off", "prenormalize": "on",
                       "topup": "all b0s, SUPPLEMENTAL/topup.cnf", "eddy": "eddy_cuda --repol --cnr_maps --topup (PreQual default: eddy_openmp)",
                       "eddy_mask": "on", "postnormalize": "off", "correct_bias": "off", "improbable_mask": "off",
                       "split_outputs": "per-scan copy of PREPROCESSED", "bval_threshold": BVAL_THR, "pe_axis": a.pe_axis}

    # 1. sform + bval threshold + bvec check ------------------------------------------------
    D = a.out / "CHECKED"
    D.mkdir(exist_ok=True)
    for s in scans:
        p = D / s["name"]
        s.update(dwi=Path(f"{p}.nii.gz"), bval=Path(f"{p}.bval"), bvec=Path(f"{p}.bvec"))
        if s["dwi"].exists():
            continue
        c.step(f"check {s['name']}")
        img = nib.load(f"{s['prefix']}.nii.gz")
        d = np.asarray(img.dataobj, dtype=np.float32)
        d = d[..., None] if d.ndim == 3 else d
        b = np.atleast_1d(np.loadtxt(f"{s['prefix']}.bval"))
        g = np.loadtxt(f"{s['prefix']}.bvec").reshape(3, -1)
        mag = np.linalg.norm(g, axis=0)
        keep = ~((mag > 1.2) | ((mag < 0.8) & (mag > 0.01)) | ((b > 0) & (mag <= 0.01)))
        assert keep.all(), f"{s['name']}: PreQual would drop volumes {np.where(~keep)[0]}"
        assert d.shape[-1] == len(b) == g.shape[1]
        b = np.where(b < BVAL_THR, 0, b)
        save(d, img.affine, s["dwi"])           # PreQual nii_sform: rewrite with the sform affine
        np.savetxt(s["bval"], b[None], fmt="%g")
        np.savetxt(s["bvec"], g, fmt="%.8f")

    # 2. dwidenoise per scan (degibbs and Rician are off by default in PreQual) ----------------------
    D = a.out / "DENOISED"
    D.mkdir(exist_ok=True)
    for s in scans:
        den, noise = D / f"{s['name']}_denoised.nii.gz", D / f"{s['name']}_noise.nii.gz"
        if not den.exists():
            nvol = nib.load(str(s["dwi"])).shape[-1] if nib.load(str(s["dwi"])).ndim == 4 else 1
            if nvol > 1:
                c.step(f"dwidenoise {s['name']} ({nvol} volumes)")
                c.sh(["dwidenoise", s["dwi"], den, "-noise", noise, "-force", "-nthreads", str(a.threads - 1)])
            else:
                shutil.copy(s["dwi"], den)
        s["deg"], s["noise"] = den, noise

    # 4. prenormalize ------------------------------------------------------------------------
    D = a.out / "PRENORMALIZED"
    D.mkdir(exist_ok=True)
    if "gains" not in c.qc:
        ref = None
        gains = {}
        for i, s in enumerate(scans):
            c.step(f"prenormalize {s['name']}")
            mb = mean_b0(s["deg"], s["bval"], D / f"{s['name']}_b0avg.nii.gz")
            bet_mask(c, mb, D / f"{s['name']}_b0avg_mask.nii.gz")
            img = np.asarray(nib.load(str(mb)).dataobj, np.float32)[nib.load(str(D / f"{s['name']}_b0avg_mask.nii.gz")).get_fdata() > 0]
            if i == 0:
                ref, gain = img, 1.0
            else:
                gain = float(_calc_gain(ref, img))
            d, im = load4(s["deg"])
            save(d * gain, im.affine, D / f"{s['name']}_norm.nii.gz")
            gains[s["name"]] = gain
        c.qc["gains"] = gains
        c.save_qc()
    for s in scans:
        s["norm"] = D / f"{s['name']}_norm.nii.gz"

    # 5. prep: merge, acqparams, index; topup b0s ---------------------------------------------
    TD, ED = a.out / "TOPUP", a.out / "EDDY"
    TD.mkdir(exist_ok=True)
    ED.mkdir(exist_ok=True)
    pe_vec = {"i+": "1 0 0", "i-": "-1 0 0", "j+": "0 1 0", "j-": "0 -1 0"}
    acq, index, nb_tot = [], [], 1
    bvals = [np.atleast_1d(np.loadtxt(s["bval"])) for s in scans]
    for s, b in zip(scans, bvals):
        nb = int((b == 0).sum())
        acq += [f"{pe_vec[a.pe_axis + s['pe']]} {s['rt']:g}"] * nb
        index += [str(nb_tot)] * len(b)
        nb_tot += nb
    ein = ED / "preproc_input.nii.gz"
    if not ein.exists():
        c.step("merge scans for eddy / extract all b0s for topup")
        arrs = [load4(s["norm"]) for s in scans]
        aff = arrs[0][1].affine
        merged = np.concatenate([x[0] for x in arrs], -1)
        save(merged, aff, ein)
        bm = np.concatenate(bvals)
        save(merged[..., bm == 0], aff, TD / "preproc_input_b0_all.nii.gz")
        del merged, arrs
        np.savetxt(ED / "preproc_input.bval", bm[None], fmt="%g")
        np.savetxt(ED / "preproc_input.bvec", np.concatenate([np.loadtxt(s["bvec"]).reshape(3, -1) for s in scans], 1), fmt="%.8f")
    (ED / "acqparams.txt").write_text("\n".join(acq) + "\n")
    (TD / "acqparams.txt").write_text("\n".join(acq) + "\n")
    (ED / "index.txt").write_text(" ".join(index) + "\n")
    c.qc["acqparams"] = acq
    c.qc["scan_volumes"] = {s["name"]: int(len(b)) for s, b in zip(scans, bvals)}

    # 6. topup ---------------------------------------------------------------------------------
    if not (TD / "topup_results_fieldcoef.nii.gz").exists():
        c.step(f"topup on {len(acq)} b0s")
        t0 = time.time()
        c.sh(["topup", "--verbose", f"--imain={TD / 'preproc_input_b0_all.nii.gz'}", f"--datain={TD / 'acqparams.txt'}",
              f"--config={HERE / 'topup_prequal.cnf'}", f"--iout={TD / 'preproc_input_b0_all_topped_up.nii.gz'}",
              f"--out={TD / 'topup_results'}", f"--fout={TD / 'topup_field.nii.gz'}", f"--nthr={a.threads}"])
        c.qc.setdefault("timing_s", {})["topup"] = round(time.time() - t0)
        c.save_qc()

    # 7. eddy ------------------------------------------------------------------------------------
    if not (ED / "eddy_results.nii.gz").exists():
        c.step("eddy mask: bet of the mean topup-corrected b0")
        tb, im = load4(TD / "preproc_input_b0_all_topped_up.nii.gz")
        save(tb.mean(-1), im.affine, ED / "b0_topup_avg.nii.gz")
        bet_mask(c, ED / "b0_topup_avg.nii.gz", ED / "eddy_mask.nii.gz")
        c.step("eddy_cuda --repol --cnr_maps --topup")
        t0 = time.time()
        c.sh([os.environ.get("EDDY", "eddy_cuda"), "--verbose", f"--imain={ein}", f"--bvals={ED / 'preproc_input.bval'}",
              f"--bvecs={ED / 'preproc_input.bvec'}", f"--mask={ED / 'eddy_mask.nii.gz'}", f"--acqp={ED / 'acqparams.txt'}",
              f"--index={ED / 'index.txt'}", "--repol", "--cnr_maps", f"--out={ED / 'eddy_results'}",
              f"--topup={TD / 'topup_results'}"], env={"OMP_NUM_THREADS": T})
        c.qc.setdefault("timing_s", {})["eddy"] = round(time.time() - t0)
        c.save_qc()

    # 8. N4: --correct_bias is off by default in PreQual -> eddy output goes to PREPROCESSED unchanged ---------
    bval_m, bvec_r = ED / "preproc_input.bval", ED / "eddy_results.eddy_rotated_bvecs"

    # 9. PREPROCESSED + mask + split outputs ------------------------------------------------------
    P = a.out / "PREPROCESSED"
    P.mkdir(exist_ok=True)
    if not (P / "mask.nii.gz").exists():
        c.step("PREPROCESSED: dwmri, mask (bet of mean b0), split per scan")
        shutil.copy(ED / "eddy_results.nii.gz", P / "dwmri.nii.gz")
        shutil.copy(bval_m, P / "dwmri.bval")
        shutil.copy(bvec_r, P / "dwmri.bvec")
        mean_b0(P / "dwmri.nii.gz", P / "dwmri.bval", P / "b0_avg.nii.gz")
        bet_mask(c, P / "b0_avg.nii.gz", P / "mask.nii.gz")
        d, im = load4(P / "dwmri.nii.gz")
        b, g = np.loadtxt(P / "dwmri.bval"), np.loadtxt(P / "dwmri.bvec")
        o = 0
        (P / "split").mkdir(exist_ok=True)
        for s, bb in zip(scans, bvals):
            n = len(bb)
            save(d[..., o:o + n], im.affine, P / "split" / f"{s['name']}.nii.gz")
            np.savetxt(P / "split" / f"{s['name']}.bval", b[None, o:o + n], fmt="%g")
            np.savetxt(P / "split" / f"{s['name']}.bvec", g[:, o:o + n], fmt="%.8f")
            o += n
        del d

    # 10. tensor + scalars (QC) ---------------------------------------------------------------------
    S = a.out / "SCALARS"
    S.mkdir(exist_ok=True)
    if not (S / "fa.nii.gz").exists():
        c.step("dwi2tensor + scalars")
        c.sh(["dwi2tensor", P / "dwmri.nii.gz", S / "tensor.nii.gz", "-fslgrad", P / "dwmri.bvec", P / "dwmri.bval",
              "-mask", P / "mask.nii.gz", "-force", "-nthreads", str(a.threads - 1), "-quiet"])
        c.sh(["tensor2metric", S / "tensor.nii.gz", "-fa", S / "fa.nii.gz", "-adc", S / "md.nii.gz", "-ad", S / "ad.nii.gz",
              "-rd", S / "rd.nii.gz", "-vector", S / "v1.nii.gz", "-num", "1", "-modulate", "none", "-mask", P / "mask.nii.gz",
              "-force", "-quiet"])

    # 11. dwigradcheck (QC) --------------------------------------------------------------------------
    O = a.out / "OPTIMIZED_BVECS"
    O.mkdir(exist_ok=True)
    if "gradcheck" not in c.qc:
        c.step("dwigradcheck")
        for f in ("dwmri.bval", "dwmri.bvec"):
            (O / f).unlink(missing_ok=True)
        c.sh(["dwigradcheck", P / "dwmri.nii.gz", "-fslgrad", P / "dwmri.bvec", P / "dwmri.bval", "-export_grad_fsl",
              O / "dwmri.bvec", O / "dwmri.bval", "-mask", P / "mask.nii.gz", "-scratch", O / "TEMP", "-force",
              "-nthreads", str(a.threads - 1)])
        shutil.rmtree(O / "TEMP", ignore_errors=True)
        g0, g1 = np.loadtxt(P / "dwmri.bvec"), np.loadtxt(O / "dwmri.bvec")
        nz = np.linalg.norm(g0, axis=0) > 0.5
        dots = np.abs((g0[:, nz] * g1[:, nz]).sum(0))
        same = np.allclose(g0, g1, atol=1e-4)
        c.qc["gradcheck"] = {"unchanged": bool(same), "min_abs_dot_eddy_vs_optimized": float(dots.min()),
                             "per_axis_sign_vs_eddy": [float(np.sign((g0[k, nz] * g1[k, nz]).sum())) for k in range(3)]}

    # QC summary ---------------------------------------------------------------------------------------
    mv = np.loadtxt(ED / "eddy_results.eddy_movement_rms")
    ol = np.loadtxt(ED / "eddy_results.eddy_outlier_map", skiprows=1) if (ED / "eddy_results.eddy_outlier_map").exists() else None
    fld = np.asarray(nib.load(str(TD / "topup_field.nii.gz")).dataobj, np.float32)
    msk = nib.load(str(ED / "eddy_mask.nii.gz")).get_fdata() > 0
    c.qc["eddy"] = {"abs_rms_mm_mean": float(mv[:, 0].mean()), "rel_rms_mm_mean": float(mv[:, 1].mean()),
                    "outlier_slices_frac": float(ol.mean()) if ol is not None else None}
    c.qc["topup_field_hz_in_mask"] = {"p1": float(np.percentile(fld[msk], 1)), "p50": float(np.median(fld[msk])),
                                      "p99": float(np.percentile(fld[msk], 99)),
                                      "max_abs_shift_vox_p99": float(np.percentile(np.abs(fld[msk]), 99) * scans[0]["rt"])}
    c.save_qc()
    c.step("DONE")


if __name__ == "__main__":
    main()
