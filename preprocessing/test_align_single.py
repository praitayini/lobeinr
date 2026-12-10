"""Bring the split's raw dir95_LR test volumes into the PreQual'd input space with ONE resample per volume.

Test volumes never enter PreQual (no denoising, no eddy). They get only what the input chain estimated:
1. Estimation (no test data resampled): applytopup --method=jac with the input chain's topup field on the raw dir95_LR
   run; each undistorted raw input volume is registered rigidly (flirt 6 dof, normcorr, no search, eddy mask) to its
   eddy-corrected version; each test volume takes the rigid transform interpolated in acquisition time between the
   bracketing input b0s (rotation slerp, translation linear), as test_align_v14.py.
2. Application, one interpolation like eddy's own output (cubic B-spline + topup Jacobian): for every output voxel x,
   y = M_r x (rigid, MRtrix template->moving convention, as mrtransform -linear), then the raw sample position is
   y + s(y) e_pe with s = field_Hz x readout time (voxels along the PE axis); value = spline(raw)(y + s e_pe) x (1 + ds/dpe)(y).
   The sign of s is fixed per subject against applytopup's own output (identity rigid transform).
3. Gradients rotated with mrtransform -linear M_r semantics (tiny crop, same template frame); values clamped at 0.
Outputs (data_v14 layout): test_dwi.nii.gz (= test_dwi_raw.nii.gz), test_dwi.{bval,bvec,b}, test_moco.json.
Usage: test_align_single.py <raw_dir95_prefix> <prequal_out_dir> <input_dir>
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import map_coordinates, spline_filter
from scipy.spatial.transform import Rotation, Slerp

NT = int(os.environ.get("THREADS", "8"))
ENV = dict(os.environ, OMP_NUM_THREADS="1")


def sh(cmd):
    subprocess.run([str(c) for c in cmd], check=True, env=ENV, capture_output=True)


def idx(p: Path) -> list[int]:
    t = p.read_text().strip()
    return [int(x) for x in t.split(",")] if t else []


def load44(p: Path) -> np.ndarray:
    m = np.loadtxt(p)
    return np.vstack([m[:3], [0, 0, 0, 1]]) if m.shape[0] == 3 else m


def rms(M: np.ndarray, centre: np.ndarray) -> float:
    D = M - np.eye(4)
    A, t = D[:3, :3], D[:3, 3] + D[:3, :3] @ centre
    return float(np.sqrt(80.0 ** 2 / 5 * np.trace(A.T @ A) + t @ t))


def interp(times, mats, targets):
    sl = Slerp(times, Rotation.from_matrix(np.stack([mats[v][:3, :3] for v in times])))
    tr = np.stack([mats[v][:3, 3] for v in times])
    out = {}
    for v in targets:
        vc = float(np.clip(v, times[0], times[-1]))
        M = np.eye(4)
        M[:3, :3] = sl([vc]).as_matrix()[0]
        M[:3, 3] = [np.interp(vc, times, tr[:, k]) for k in range(3)]
        out[v] = M
    return out


class Resampler:
    """Single cubic B-spline resample of a raw volume through rigid M (template->moving) + topup displacement."""

    def __init__(self, aff: np.ndarray, shape, field_hz: np.ndarray, rt: float, axis: int):
        self.aff, self.inv, self.shape, self.axis = aff, np.linalg.inv(aff), shape, axis
        self.s = (field_hz * rt).astype(np.float64)
        self.ds = np.gradient(self.s, axis=axis)
        ijk = np.indices(shape, dtype=np.float64).reshape(3, -1)
        self.world = aff[:3, :3] @ ijk + aff[:3, 3:4]

    def __call__(self, vol: np.ndarray, M: np.ndarray, sign: float, coeffs: np.ndarray | None = None) -> np.ndarray:
        y = self.inv[:3, :3] @ (M[:3, :3] @ self.world + M[:3, 3:4]) + self.inv[:3, 3:4]
        s = map_coordinates(self.s, y, order=1, mode="nearest")
        jac = 1.0 + sign * map_coordinates(self.ds, y, order=1, mode="nearest")
        y[self.axis] += sign * s
        c = spline_filter(vol.astype(np.float64), order=3) if coeffs is None else coeffs
        v = map_coordinates(c, y, order=3, mode="constant", cval=0.0, prefilter=False) * jac
        return v.reshape(self.shape).astype(np.float32)


def nrmse(a, b, m):
    return float(np.sqrt(np.mean((a[m] - b[m]) ** 2)) / np.mean(np.abs(b[m])))


def main():
    rawp, Q, O = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    E, TD = Q / "EDDY", Q / "TOPUP"
    inp, test = idx(O / "input_indices.txt"), idx(O / "test_indices.txt")
    bval = np.loadtxt(f"{rawp}.bval")
    (O / "work").mkdir(exist_ok=True)
    tu = O / "work" / "raw_dir95_topup_jac.nii.gz"
    if not tu.exists():
        sh(["applytopup", f"--imain={rawp}.nii.gz", f"--datain={TD / 'acqparams.txt'}", "--inindex=1",
            f"--topup={TD / 'topup_results'}", "--method=jac", f"--out={tu}", "--datatype=float"])
    acq = np.loadtxt(TD / "acqparams.txt", ndmin=2)[0]
    pe_axis, rt = int(np.argmax(np.abs(acq[:3]))), float(acq[3])
    rimg = nib.load(f"{rawp}.nii.gz")
    dimg = nib.load(str(tu))
    eimg = nib.load(str(E / "eddy_results.nii.gz"))
    assert np.allclose(rimg.affine, eimg.affine, atol=1e-4) and rimg.shape[:3] == eimg.shape[:3]
    field = np.asarray(nib.load(str(TD / "topup_field.nii.gz")).dataobj, np.float32)
    emask = nib.load(str(E / "eddy_mask.nii.gz")).get_fdata() > 0
    with tempfile.TemporaryDirectory(dir=O / "work") as tdn:
        td = Path(tdn)
        tmpl = td / "tmpl.nii.gz"
        nib.save(nib.Nifti1Image(np.asarray(eimg.dataobj[..., 0], dtype=np.float32), eimg.affine), str(tmpl))

        def reg(k):
            r = inp[k]
            fi, fr = td / f"in_{r}.nii.gz", td / f"ref_{r}.nii.gz"
            nib.save(nib.Nifti1Image(np.asarray(dimg.dataobj[..., r], dtype=np.float32), dimg.affine), str(fi))
            nib.save(nib.Nifti1Image(np.asarray(eimg.dataobj[..., k], dtype=np.float32), eimg.affine), str(fr))
            sh(["flirt", "-in", fi, "-ref", fr, "-refweight", E / "eddy_mask.nii.gz", "-dof", "6", "-cost", "normcorr",
                "-nosearch", "-omat", td / f"r_{r}.mat"])
            sh(["transformconvert", td / f"r_{r}.mat", fi, fr, "flirt_import", td / f"r_{r}_mr.txt", "-quiet", "-force"])
            return r, load44(td / f"r_{r}_mr.txt")

        with ThreadPoolExecutor(NT) as ex:
            mats = dict(ex.map(reg, range(len(inp))))
        b0s = [r for r in inp if bval[r] < 50]
        per_test_all = interp(inp, mats, test)
        per_test = interp(b0s, mats, test)
        centre = (eimg.affine @ np.r_[np.array(eimg.shape[:3]) / 2, 1])[:3]
        dwi_in = [r for r in inp if bval[r] >= 50]
        at_in_b0 = interp(b0s, mats, dwi_in)
        d_in = [rms(np.linalg.inv(at_in_b0[r]) @ mats[r], centre) for r in dwi_in]
        d_te = [rms(np.linalg.inv(per_test[r]) @ per_test_all[r], centre) for r in test]

        rs = Resampler(eimg.affine, eimg.shape[:3], field, rt, pe_axis)
        # sign of the displacement: identity rigid transform must reproduce applytopup --method=jac
        r0 = b0s[0]
        raw0 = np.asarray(rimg.dataobj[..., r0], np.float32)
        tu0 = np.asarray(dimg.dataobj[..., r0], np.float32)
        sign_err = {sg: nrmse(rs(raw0, np.eye(4), sg), tu0, emask) for sg in (1.0, -1.0)}
        sign = min(sign_err, key=sign_err.get)
        assert sign_err[sign] < 0.5 * sign_err[-sign], f"topup sign ambiguous {sign_err}"

        # QC on the input volumes: single resample with their own transform vs eddy's output, and the old two-step chain
        qc_in = {}
        for k, r in enumerate(inp):
            e = np.asarray(eimg.dataobj[..., k], np.float32)
            one = rs(np.asarray(rimg.dataobj[..., r], np.float32), mats[r], sign)
            qc_in[str(r)] = {"b": float(bval[r]), "nrmse_single_vs_eddy": nrmse(one, e, emask),
                             "corr_single_vs_eddy": float(np.corrcoef(one[emask], e[emask])[0, 1])}
        for r in [b0s[len(b0s) // 2]] + dwi_in[:: max(1, len(dwi_in) // 4)]:
            k = inp.index(r)
            np.savetxt(td / "m_old.txt", mats[r])
            nib.save(nib.Nifti1Image(np.asarray(dimg.dataobj[..., r], np.float32), dimg.affine), str(td / "u.nii.gz"))
            sh(["mrtransform", td / "u.nii.gz", td / "old.nii", "-linear", td / "m_old.txt", "-template", tmpl,
                "-interp", "sinc", "-nthreads", str(NT), "-quiet", "-force"])
            old = np.asarray(nib.load(str(td / "old.nii")).dataobj, np.float32)
            e = np.asarray(eimg.dataobj[..., k], np.float32)
            qc_in[str(r)]["nrmse_twostep_vs_eddy"] = nrmse(old, e, emask)

        if not test:   # a setting that uses every direction (sp30): QC only, no test files
            neg = None
        def apply(r):
            return r, rs(np.asarray(rimg.dataobj[..., r], np.float32), per_test[r], sign)

        with ThreadPoolExecutor(min(NT, 4)) as ex:
            vols = dict(ex.map(apply, test))
        if test:
            out = np.stack([vols[r] for r in test], -1)
            neg = {"all": float((out < 0).mean()), "eddy_mask": float((out[emask] < 0).mean())}
            out = np.maximum(out, 0)
            hdr = eimg.header.copy()
            hdr.set_data_dtype(np.float32)
            hdr["scl_slope"], hdr["scl_inter"] = np.nan, np.nan
            nib.save(nib.Nifti1Image(out, eimg.affine, hdr), str(O / "test_dwi.nii.gz"))

            # gradients: mrtransform -linear semantics on a 2x2x2 crop in the same template frame
            crop = ["-coord", "0", "0:1", "-coord", "1", "0:1", "-coord", "2", "0:1"]
            sh(["mrconvert", tmpl, td / "tt.mif", *crop, "-quiet", "-force"])

            def grad(r):
                np.savetxt(td / f"m_{r}.txt", per_test[r])
                sh(["mrconvert", f"{rawp}.nii.gz", td / f"v_{r}.mif", "-fslgrad", f"{rawp}.bvec", f"{rawp}.bval", "-coord", "3",
                    str(r), *crop, "-quiet", "-force"])
                sh(["mrtransform", td / f"v_{r}.mif", td / f"a_{r:03d}.mif", "-linear", td / f"m_{r}.txt", "-template",
                    td / "tt.mif", "-interp", "linear", "-nthreads", "1", "-quiet", "-force"])

            with ThreadPoolExecutor(NT) as ex:
                list(ex.map(grad, test))
            sh(["mrcat", *[td / f"a_{r:03d}.mif" for r in test], td / "cat.mif", "-axis", "3", "-quiet", "-force"])
            sh(["mrinfo", td / "cat.mif", "-export_grad_fsl", O / "test_dwi.bvec", O / "test_dwi.bval",
                "-export_grad_mrtrix", O / "test_dwi.b", "-quiet", "-force"])
    if test:
        shutil.copy(O / "test_dwi.nii.gz", O / "test_dwi_raw.nii.gz")
    disp_in = {str(r): rms(mats[r], centre) for r in inp}
    b0q = [v["nrmse_single_vs_eddy"] for v in qc_in.values() if v["b"] < 50]
    dwq = [v["nrmse_single_vs_eddy"] for v in qc_in.values() if v["b"] >= 50]
    res = {"method": "estimation: applytopup --method=jac (input topup field) on raw dir95_LR, flirt undistorted raw input "
                     "vol -> its eddy-corrected vol, test transform = slerp/linear between bracketing input b0s; "
                     "application: ONE cubic B-spline resample of the raw test volume through rigid x topup displacement, "
                     "x topup Jacobian (eddy's interpolation and modulation); clamp >= 0; no degibbs, no N4, no denoising",
           "n_input": len(inp), "n_test": len(test), "test_indices": test,
           "pe_axis": pe_axis, "readout_time_s": rt, "displacement_sign": sign,
           "sign_check_nrmse_vs_applytopup": {str(k): v for k, v in sign_err.items()},
           "input_rms_mm_vs_identity": disp_in, "max_input_rms_mm": max(disp_in.values()),
           "test_rms_mm_vs_identity": {str(r): rms(per_test[r], centre) for r in test},
           "dwi_input_vs_b0interp_rms_mm": {"median": float(np.median(d_in)), "max": float(np.max(d_in))},
           "test_allvol_vs_b0interp_rms_mm": {"median": float(np.median(d_te)), "max": float(np.max(d_te))} if d_te else None,
           "input_vol_qc": qc_in,
           "input_single_vs_eddy_nrmse_median": {"b0": float(np.median(b0q)), "dwi": float(np.median(dwq))},
           "test_negative_fraction_before_clamp": neg,
           "matrices": {str(r): per_test[r].tolist() for r in test}}
    (O / "test_moco.json").write_text(json.dumps(res, indent=1))
    tu.unlink()
    print("test", len(test), "sign", sign, "sign check", sign_err, "input single-vs-eddy NRMSE median b0 %.4f dwi %.4f"
          % (np.median(b0q), np.median(dwq)), "max input RMS %.2f mm" % res["max_input_rms_mm"])


if __name__ == "__main__":
    main()
