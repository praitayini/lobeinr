"""Stage one (subject, split) as a data directory every v14 baseline reads.

Layout of experiments/baselines_v14/staged/<subject>/<split>/ (symlinks where possible):
  dwmri.{nii.gz,bval,bvec}  all volumes of the run (b0 + train + val + test; test only ever read by the scorer)
  mask_full.nii.gz, mask.nii.gz  prediction / training mask (copied from the source; must not depend on test volumes)
  {train,val,test}_indices_<split>.txt  indices into all volumes
  source.json  where it came from
Sources:
  --legacy-dir data/<S>/preprocessed --legacy-tag v7   existing non-denoised data (smoke test; split std = v7)
  --v14-dir data_v14/<S>/<split>                        PreQual'd leak-free inputs (layout per prequal_v14/SPLITS.md)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

E = Path(__file__).resolve().parent


def link(src: Path, dst: Path) -> None:
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    os.symlink(src.resolve(), dst)


def read_idx(p: Path) -> list[int]:
    t = p.read_text().strip()
    return [int(x) for x in t.replace("\n", ",").split(",") if x.strip()] if t else []


def stage_v14(d: Path, out: Path, split: str) -> None:
    import nibabel as nib
    import numpy as np
    inp, test = read_idx(d / "input_indices.txt"), read_idx(d / "test_indices.txt")
    tr, va = read_idx(d / "train_indices.txt"), read_idx(d / "val_indices.txt")
    assert inp == sorted(inp) and test == sorted(test)
    img = nib.load(str(d / "dwi.nii.gz"))
    arrs = [np.asarray(img.dataobj, dtype=np.float32)]
    bv, bc = [np.loadtxt(d / "dwi.bval", ndmin=1)], [np.loadtxt(d / "dwi.bvec", ndmin=2)]
    assert arrs[0].shape[-1] == len(inp) == len(bv[0])
    if test:
        timg = nib.load(str(d / "test_dwi.nii.gz"))
        assert np.allclose(timg.affine, img.affine, atol=1e-4) and timg.shape[:3] == img.shape[:3]
        t = np.asarray(timg.dataobj, dtype=np.float32)
        arrs.append(t if t.ndim == 4 else t[..., None])
        bv.append(np.loadtxt(d / "test_dwi.bval", ndmin=1))
        bc.append(np.loadtxt(d / "test_dwi.bvec", ndmin=2))
        assert arrs[1].shape[-1] == len(test) == len(bv[1])
    raw = np.array(inp + test)
    order = np.argsort(raw)
    pos = {int(r): i for i, r in enumerate(raw[order])}
    data = np.concatenate(arrs, -1)[..., order]
    bval = np.concatenate(bv)[order]
    bvec = np.concatenate(bc, 1)[:, order]
    hdr = img.header.copy()
    hdr.set_data_dtype(np.float32)
    hdr["scl_slope"], hdr["scl_inter"] = np.nan, np.nan
    for p in ("dwmri.nii.gz", "dwmri.bval", "dwmri.bvec"):
        if (out / p).is_symlink() or (out / p).exists():
            (out / p).unlink()
    nib.save(nib.Nifti1Image(data, img.affine, hdr), str(out / "dwmri.nii.gz"))
    np.savetxt(out / "dwmri.bval", bval[None], fmt="%g")
    np.savetxt(out / "dwmri.bvec", bvec, fmt="%.8f")
    for m in ("mask_full", "mask"):
        shutil.copy(d / "mask.nii.gz", out / f"{m}.nii.gz")
    for k, ix in (("train", tr), ("val", va), ("test", test)):
        (out / f"{k}_indices_{split}.txt").write_text(",".join(str(pos[i]) for i in ix) + "\n")
    (out / "raw_index.txt").write_text(",".join(map(str, raw[order])) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--legacy-dir", type=Path)
    ap.add_argument("--legacy-tag")
    ap.add_argument("--v14-dir", type=Path)
    a = ap.parse_args()
    out = E / "staged" / a.subject / a.split
    out.mkdir(parents=True, exist_ok=True)
    if a.legacy_dir:
        d, t = a.legacy_dir, a.legacy_tag
        for ext in ("nii.gz", "bval", "bvec"):
            link(d / f"dwmri.{ext}", out / f"dwmri.{ext}")
        for m in ("mask_full", "mask"):
            shutil.copy(d / f"{m}.nii.gz", out / f"{m}.nii.gz")
        for s in ("train", "val", "test"):
            shutil.copy(d / f"{s}_indices_{t}.txt", out / f"{s}_indices_{a.split}.txt")
        src = {"kind": "legacy", "dir": str(d.resolve()), "tag": t}
    elif a.v14_dir:
        stage_v14(a.v14_dir, out, a.split)
        src = {"kind": "v14", "dir": str(a.v14_dir.resolve()),
               "volumes": "input dwi.nii.gz (b0 + train + val, MP-PCA/degibbs/eddy/N4) + test_dwi.nii.gz (degibbs + aligned"
                          " + /N4), merged in raw dir95 index order; excluded volumes dropped; indices remapped",
               "mask": "input mask.nii.gz (bet on the input mean b0)"}
    else:
        raise SystemExit("need --legacy-dir or --v14-dir")
    (out / "source.json").write_text(json.dumps(src, indent=1) + "\n")
    print(out)


if __name__ == "__main__":
    main()
