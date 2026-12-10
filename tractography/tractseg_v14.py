"""Tractography validation A: TractSeg directly on peak images (method vs reference).

TractSeg's default input is a 9-channel peak image (3 peaks, MRtrix sh2peaks layout, world/scanner-frame vectors);
we never pass raw diffusion (no --raw_diffusion_input). TractSeg normalizes the input to mean 0 / std 1 per image,
so the absolute peak amplitude scale does not matter. It requires MNI-like axis signs (affine diagonal -, +, +, i.e.
FSL/HCP LAS storage); otherwise it flips the array internally and flips the outputs back. The peak vectors are not
sign-flipped, because they are in world space. Our HCP grids are LAS at 1.25 mm, which is TractSeg's native setting.

Method peaks: --peaks (used as is, zeroed outside the brain mask) or --fod (own fODF -> tournier07 -> sh2peaks -num 3
inside the brain mask). Reference peaks: sh2peaks of <ref-dir>/wmfod.nii.gz inside the brain mask (the ref-dir
peaks.nii.gz when it already covers the brain mask), i.e. the same peak extraction as for the methods.
FA for the along-bundle FA profile: each DWI's own FA (dwi2tensor on all volumes inside the brain mask): reference =
ref DWI; method = --fa, or the dc DWI (measured b0+train+val + predicted test) of --pred-dir, or the measured
b0+train+val (P0). Metrics: experiments/eval_v12/tract_metrics.py, unchanged (Dice per bundle of 72, FA-profile r and
MAE over 20 bins along the reference bundle axis, peak coherence inside the reference bundles).

Usage
  tractseg_v14.py --subject S --tag T --reference [--endings]                    # once per subject / reference
  tractseg_v14.py --subject S --tag T --name NAME (--peaks P | --fod F[:basis]) [--fa FA | --pred-dir D | --p0-fa]
  common: [--layout v12|v14] [--data-dir] [--mask] [--ref-dir] [--ref-dwi-dir] [--ref-tract-dir DIR] [--out-root]
          [--cpu] [--force]
  --ref-tract-dir uses an existing TractSeg reference dir (fa.nii.gz, peaks.nii.gz, bundle_segmentations/) instead.
Outputs: <out-root>/tractseg/<S>/reference/  and  <out-root>/tractseg/<S>/<T>/<NAME>/{peaks.nii.gz, fa.nii.gz,
  bundle_segmentations/, tract_metrics.json, tractseg.log, timing.json}.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "evaluation")]
import score_v14 as sv  # noqa: E402

ROOT = sv.ROOT
TRACTO = Path(os.environ["TRACTO_ENV"]) / "bin"
TRACT_METRICS = HERE / "tract_metrics.py"
GPU_LOCK = HERE / ".tractseg_gpu.lock"
NT = os.environ.get("NT", "8")


def run(cmd, **kw):
    subprocess.run([str(c) for c in cmd], check=True, env=kw.pop("env", sv.ENV), **kw)


def masked_peaks(src: Path, mask: np.ndarray, out: Path):
    img = nib.load(str(src))
    p = np.nan_to_num(np.asarray(img.dataobj, dtype=np.float32))
    assert p.shape[-1] == 9 and p.shape[:3] == mask.shape, p.shape
    p[~mask] = 0
    nib.save(nib.Nifti1Image(p, img.affine), str(out))


def peaks_from_fod(fod: Path, basis: str, mask_path: Path, out: Path):
    tmp = out.parent / "fod_tournier.nii.gz"
    if basis == "descoteaux07":
        sv.own_to_mrtrix(fod, tmp)
    else:
        sv.copy_mrtrix(fod, tmp)
    run(["sh2peaks", tmp, out, "-num", "3", "-mask", mask_path, "-quiet", "-force", "-nthreads", NT])
    tmp.unlink()


def fa_from(dwi: Path, bvec: Path, bval: Path, vols: np.ndarray | None, mask_path: Path, out: Path):
    tmp = out.parent / "fa_dwi.mif"
    cmd = ["mrconvert", dwi, tmp, "-fslgrad", bvec, bval, "-quiet", "-force"]
    if vols is not None:
        cmd += ["-coord", "3", ",".join(map(str, vols))]
    run(cmd)
    run(["dwi2tensor", tmp, out.parent / "dt.mif", "-mask", mask_path, "-quiet", "-force", "-nthreads", NT])
    run(["tensor2metric", out.parent / "dt.mif", "-fa", out, "-quiet", "-force"])
    tmp.unlink()
    (out.parent / "dt.mif").unlink()


def tractseg(peaks: Path, out_dir: Path, kinds: list[str], cpu: bool) -> float:
    env = dict(sv.ENV, PATH=f"{TRACTO}:" + sv.ENV["PATH"], OMP_NUM_THREADS=NT, MKL_NUM_THREADS=NT)
    env.pop("PYTHONPATH", None)
    if cpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    t0 = time.time()
    with open(GPU_LOCK, "w") as lk, open(out_dir / "tractseg.log", "a") as log:
        if not cpu:
            fcntl.flock(lk, fcntl.LOCK_EX)
        for k in kinds:
            run([TRACTO / "TractSeg", "-i", peaks, "-o", out_dir, "--output_type", k, "--nr_cpus", NT],
                env=env, stdout=log, stderr=subprocess.STDOUT)
    return time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subject", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--layout", choices=["v12", "v14"], default="v12")
    ap.add_argument("--data-dir", type=Path)
    ap.add_argument("--mask", type=Path)
    ap.add_argument("--ref-dir", type=Path)
    ap.add_argument("--ref-dwi-dir", type=Path)
    ap.add_argument("--ref-tract-dir", type=Path, help="existing reference TractSeg dir (skip building the reference)")
    ap.add_argument("--out-root", type=Path, default=ROOT / "results_v14/eval/ref_v11indep")
    ap.add_argument("--reference", action="store_true")
    ap.add_argument("--endings", action="store_true", help="reference: also endings_segmentation (needed by ifod2_v14)")
    ap.add_argument("--name")
    ap.add_argument("--peaks", type=Path)
    ap.add_argument("--fod")
    ap.add_argument("--fa", type=Path)
    ap.add_argument("--pred-dir", type=Path)
    ap.add_argument("--p0-fa", action="store_true")
    ap.add_argument("--no-mask-peaks", action="store_true", help="use --peaks exactly as given (legacy reproduction)")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    for k in ("ref_sh", "wm_mask", "ref_shfit"):
        setattr(a, k, None)
    c = sv.Ctx(a)
    mask = np.asarray(nib.load(str(c.mask)).dataobj) > 0
    base = a.out_root / "tractseg" / c.S
    ref_out = a.ref_tract_dir or base / "reference"
    tm = {}

    if a.reference:
        o = base / "reference"
        o.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        if a.force or not (o / "peaks.nii.gz").exists():
            rp = c.refs["msmt"][1]
            covered = rp.exists() and (np.abs(np.nan_to_num(np.asarray(nib.load(str(rp)).dataobj))).sum(-1)[mask] > 0).mean() > 0.95
            if covered:
                masked_peaks(rp, mask, o / "peaks.nii.gz")
            else:
                run(["sh2peaks", c.refs["msmt"][0], o / "peaks.nii.gz", "-num", "3", "-mask", c.mask, "-quiet",
                     "-force", "-nthreads", NT])
        if a.force or not (o / "fa.nii.gz").exists():
            rdw, rbval, rbvec = c.ref_dwi
            fa_from(rdw, rbvec, rbval, None, c.mask, o / "fa.nii.gz")
        tm["prep"] = time.time() - t0
        kinds = ([] if (o / "bundle_segmentations").exists() and not a.force else ["tract_segmentation"]) + \
                (["endings_segmentation"] if a.endings and (a.force or not (o / "endings_segmentations").exists()) else [])
        tm["tractseg"] = tractseg(o / "peaks.nii.gz", o, kinds, a.cpu) if kinds else 0.0
        (o / "timing.json").write_text(json.dumps(tm, indent=1))
        (o / "src.json").write_text(json.dumps({"ref_dir": str(c.ref), "ref_dwi_dir": str(c.ref_dwi_dir),
                                                "mask": str(c.mask)}, indent=1))
        print(f"reference {o}: {tm}")
        return

    assert a.name and (a.peaks or a.fod), "--name and --peaks or --fod required"
    o = base / c.T / a.name
    if (o / "tract_metrics.json").exists() and not a.force:
        print(f"exists: {o}/tract_metrics.json")
        return
    if a.force and o.exists():
        shutil.rmtree(o)
    o.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.peaks and a.no_mask_peaks:
        shutil.copy(a.peaks, o / "peaks.nii.gz")
    elif a.peaks:
        masked_peaks(a.peaks, mask, o / "peaks.nii.gz")
    else:
        f, basis = (a.fod.rsplit(":", 1) if a.fod.endswith((":tournier07", ":descoteaux07")) else (a.fod, "descoteaux07"))
        peaks_from_fod(Path(f), basis, c.mask, o / "peaks.nii.gz")
    if a.fa:
        shutil.copy(a.fa, o / "fa.nii.gz")
        fa_src = str(a.fa)
    elif a.pred_dir:
        sv.make_full_pred(c, a.pred_dir, o / "dc.nii", dc=True)
        fa_from(o / "dc.nii", c.bvec_f, c.bval_f, c.SC, c.mask, o / "fa.nii.gz")
        (o / "dc.nii").unlink()
        fa_src = f"dc DWI of {a.pred_dir}"
    else:
        fa_from(c.dwi, c.bvec_f, c.bval_f, c.M, c.mask, o / "fa.nii.gz")
        fa_src = "measured b0+train+val"
    tm["prep"] = time.time() - t0
    tm["tractseg"] = tractseg(o / "peaks.nii.gz", o, ["tract_segmentation"], a.cpu)
    t1 = time.time()
    run([sys.executable, TRACT_METRICS, ref_out, o])
    tm["metrics"] = time.time() - t1
    (o / "timing.json").write_text(json.dumps(tm, indent=1))
    (o / "src.json").write_text(json.dumps({"peaks": str(a.peaks or a.fod), "fa": fa_src, "reference": str(ref_out),
                                            "mask": str(c.mask)}, indent=1))
    print(f"{a.name}: {tm}")


if __name__ == "__main__":
    main()
