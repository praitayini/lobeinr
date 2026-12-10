"""Reference repeatability for the 38-direction reference (full cohort): split the reference chain's 38 DW volumes
(W/<sub>/ref = full/ref38 or dirsweep/ref38, MP-PCA chain) into two disjoint 19-direction halves, alternating along
a farthest-point order (sparse_bench fps_order, seed 42) computed on the RAW gradient directions of those 38 volumes
(identical for every subject; ref_halves.py used the eddy-rotated ones), fit each like the reference (dhollander on
the half, 2-tissue MSMT-CSD lmax 8,0, reference brain mask), and score half vs half and full vs half with the same
fixel scorer and 2nd-fibre recall as ref_halves.py (thr 0.1). WM = W/<sub>/score/wm.nii.gz (38-dir ref FA > 0.2, 06).
Out: $L/ref_halves38/<sub>/{wmfod_A,wmfod_B}.nii.gz, halves.json
Usage: W=... $PY scripts/ref_halves38.py sub-..."""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
import score as base  # noqa: E402

fe = base.fe
L, W = Path(os.environ["L"]), Path(os.environ["W"])
LA5C = Path(os.environ["LA5C"])
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "shared/sparse_bench"))
spec = importlib.util.spec_from_file_location("ms", Path(__file__).resolve().parents[2] / "shared/sparse_bench/make_splits.py")
ms = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ms)
ld = lambda p: np.asarray(nib.load(str(p)).dataobj, dtype=np.float32)  # noqa: E731
run = lambda c: subprocess.run([str(x) for x in c], check=True)  # noqa: E731
ri = lambda p: [int(x) for x in Path(p).read_text().replace("\n", ",").split(",") if x.strip()]  # noqa: E731
NT = os.environ.get("NT", "6")

for s in sys.argv[1:]:
    D = W / s
    R, O = D / "ref", L / "ref_halves38" / s
    O.mkdir(parents=True, exist_ok=True)
    bv = np.loadtxt(R / "dwi.bval")
    rix = ri(R / "ref_indices.txt")                      # raw volume index of each reference volume (sorted)
    graw = np.loadtxt(LA5C / s / "dwi" / f"{s}_dwi.bvec")
    graw = graw.T if graw.shape[0] == 3 else graw
    b0, dw = np.where(bv < 50)[0], np.where(bv >= 50)[0]
    assert len(dw) == 38, len(dw)
    order = dw[ms.fps_order(graw[[rix[i] for i in dw]], seed=42)]
    halves = {"A": sorted(order[0::2].tolist()), "B": sorted(order[1::2].tolist())}
    wmp = D / "score/wm.nii.gz"
    wm = ld(wmp) > 0
    fods = {"full": D / "fits/ref/csd/wmfod.nii.gz"}
    for h, ix in halves.items():
        v = ",".join(str(i) for i in sorted([*b0, *ix]))
        f = O / f"wmfod_{h}.nii.gz"
        if not f.exists():
            run(["mrconvert", R / "dwi.nii.gz", O / f"{h}.mif", "-fslgrad", R / "dwi.bvec", R / "dwi.bval", "-coord", "3", v, "-quiet", "-force"])
            run(["dwi2response", "dhollander", O / f"{h}.mif", O / f"wm_{h}.txt", O / f"gm_{h}.txt", O / f"csf_{h}.txt",
                 "-mask", R / "mask.nii.gz", "-quiet", "-force", "-nthreads", NT])
            run(["dwi2fod", "msmt_csd", O / f"{h}.mif", O / f"wm_{h}.txt", O / f"tmp_{h}.nii.gz", O / f"csf_{h}.txt", O / f"csf_{h}.nii.gz",
                 "-lmax", "8,0", "-mask", R / "mask.nii.gz", "-quiet", "-force", "-nthreads", NT])
            (O / f"tmp_{h}.nii.gz").rename(f)
            (O / f"{h}.mif").unlink()
        fods[h] = f
    (O / "halves_volumes.json").write_text(json.dumps({"rule": "fps_order(raw bvecs of the 38 ref DW volumes, seed 42); A = order[0::2], B = order[1::2]; ref volume positions",
                                                       "b0": b0.tolist(), **halves, "raw_index": {h: [rix[i] for i in ix] for h, ix in halves.items()}}, indent=1))
    analyse, CUT = base._diag()
    vox = np.flatnonzero(wm.ravel())[::3]
    idx = np.arange(int(wm.sum()))[::3]
    out = {"subject": s, "n_dirs": {k: len(v) for k, v in halves.items()}}
    for rk, mk in (("A", "B"), ("B", "A"), ("full", "A"), ("full", "B")):
        ref = fe.f2f(fods[rk], wmp, wm, O / "work" / rk, 0.1, int(NT))
        met = fe.f2f(fods[mk], wmp, wm, O / "work" / mk, 0.1, int(NT))
        r = analyse(np.nan_to_num(ld(fods[rk]).reshape(-1, 45)[vox]))
        d0 = np.nan_to_num(r["dirs"])
        sep = np.rad2deg(np.arccos(np.clip(np.abs(np.einsum("nc,nc->n", d0[:, 0], d0[:, 1])), 0, 1)))
        cross = (r["amps"][:, 1] > CUT) & (sep > 30)
        weak = (r["amps"][cross, 1] / np.maximum(r["amps"][cross, 0], 1e-6)) < 0.4
        rd = d0[:, :2][cross]
        xd, ok = met["dirs"][idx][cross], met["afd"][idx][cross] > 0
        a1 = np.where(ok, np.rad2deg(np.arccos(np.clip(np.abs(np.einsum("nkc,nc->nk", xd, rd[:, 0])), 0, 1))), 90)
        a2 = np.where(ok, np.rad2deg(np.arccos(np.clip(np.abs(np.einsum("nkc,nc->nk", xd, rd[:, 1])), 0, 1))), 90)
        got = (a2.min(1) < 20) & (a2.argmin(1) != a1.argmin(1))
        sc = fe.score(ref, met)
        out[f"{mk}_vs_{rk}"] = {"ref_fixels_per_vox": float(ref["count"].mean()), "wm_false": sc["wm"]["method_false_fixels_per_vox"],
                                "f1": sc["wm"]["fixel_f1"], "lobe2_rec": float(got.mean()), "lobe2_rec_weak": float(got[weak].mean()),
                                "n_cross": int(cross.sum()), "frac_weak": float(weak.mean())}
    (O / "halves.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))
