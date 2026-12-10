"""Score a protocol-plot run at sp30 (all dir95 directions are input: no val / test volumes, so score.py's Ctx, which needs
test_dwi, cannot be built for sp30). fODF/fixel-level steps only, with the scorer's own code (score_p2.Job):
  refit   = the scorer's refit definition applied directly: MSMT-CSD (dwi2fod msmt_csd, WM lmax 8 + GM + CSF) of the run's
            predicted_full (its own gradient table predicted_full.{bvec,bval}) over the reference brain mask, with the
            input's dhollander responses on b0 + train (data/<S>/staged/sp30/{wm,gm,csf}.txt, = Ctx.resp() for sp30)
  then    fodf, fixel, tracking_fod, lobe2, sweep (paper sweep + bins + consensus), tissue  (Job built on the sp24 Ctx only
            for its subject-level caches; every output path is the sp30 one). No signal / DTI (no withheld volumes).
Usage: score_sp30.py S M [--nt 2]  -> results/<S>/sp30/<M>/metrics.json (+ DONE)"""
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))
import score_p2 as sp  # noqa: E402

S, M = sys.argv[1], sys.argv[2]
nt = int(sys.argv[sys.argv.index("--nt") + 1]) if "--nt" in sys.argv else 2
MPR = sp.MPR
j = sp.Job(S, "sp24", M if (MPR / "runs" / S / "sp24" / M).exists() else "msmt_csd", nt, None)
j.T, j.M = "sp30", M
j.P = MPR / "runs" / S / "sp30" / M
j.W = MPR / "eval/work" / S / "sp30" / M
j.out = MPR / "results" / S / "sp30" / M / "metrics.json"
j.W.mkdir(parents=True, exist_ok=True)
j.res = json.loads(j.out.read_text()) if j.out.exists() else {}
j.res.update({"subject": S, "setting": "sp30", "method": M, "pred": str(j.P), "kind": "baseline",
              "scorer": "stats/score_sp30.py (score_p2 steps; refit applied directly; no signal/DTI: sp30 has no withheld volumes)"})
j.res.setdefault("timing", {})
j.ours = False
d = j.refit_dir()
if not (d / "fod.nii.gz").exists():
    t0 = time.time()
    tmp = d / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    st = MPR / "data" / S / "staged/sp30"
    run = lambda c: subprocess.run([str(x) for x in c], check=True)  # noqa: E731
    run(["mrconvert", j.P / "predicted_full.nii.gz", tmp / "dwi.mif", "-fslgrad", j.P / "predicted_full.bvec", j.P / "predicted_full.bval", "-quiet", "-force"])
    run(["dwi2fod", "msmt_csd", tmp / "dwi.mif", st / "wm.txt", tmp / "wm.mif", st / "gm.txt", tmp / "gm.mif", st / "csf.txt", tmp / "csf.mif",
         "-lmax", "8,0,0", "-mask", j.c.mask, "-quiet", "-force", "-nthreads", str(nt)])
    for t in ("wm", "gm", "csf"):
        run(["mrconvert", tmp / f"{t}.mif", tmp / f"{t}.nii", "-quiet", "-force"])
    sp.base.sv.copy_mrtrix(tmp / "wm.nii", d / "fod.nii.gz")
    import nibabel as nib
    import numpy as np
    for t in ("gm", "csf"):
        img = nib.load(str(tmp / f"{t}.nii"))
        nib.save(nib.Nifti1Image(np.asarray(img.dataobj, np.float32), img.affine), str(d / f"{t}.nii.gz"))
    for p in tmp.iterdir():
        p.unlink()
    tmp.rmdir()
    j.res["refit"] = {"dir": str(d), "tissues": ["wm", "gm", "csf"], "resp": str(st), "note": "applied directly to predicted_full (sp30)"}
    j.res["timing"]["refit"] = round(time.time() - t0, 1)
    j.save()
for step in ("fodf", "fixel", "tracking_fod", "lobe2", "sweep", "tissue"):
    if step in j.res and not (step == "sweep" and "orig weak all" not in j.res["sweep"].get("refit_f2f", {})):
        continue
    t0 = time.time()
    getattr(j, step)()
    j.res["timing"][step] = round(time.time() - t0, 1)
    j.summary()
    j.save()
    print(S, "sp30", M, step, "done", flush=True)
j.summary()
j.save()
(j.out.parent / "DONE").write_text(time.strftime("%F %T") + "\n")
print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in j.res["summary"].items()}))
