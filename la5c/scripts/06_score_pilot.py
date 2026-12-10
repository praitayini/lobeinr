"""Step 6. Score the pilot: the three questions of PLAN.md, per subject and across the 8 subjects.

Methods (all from the same b0 + 6 directions):  dti6 (tensor), csd6 (2-tissue MSMT-CSD), lobeinr (r2b_ss).
Reference: the same fits on b0 + the 56 other directions (work/<sub>/ref, fits/ref).

Per subject (work/<sub>/score/metrics.json):
  WM mask      reference FA > 0.2 inside both brain masks (the paper's WM rule)
  signal       NRMSE of the attenuation on the 56 unseen directions, WM: lobeinr (predicted_full / own s0) and dti6
               (dipy tensor of b0 + train, predicted at the test directions). Measured = reference chain test / b0.
  dti          FA and MD mean abs error vs the reference tensor, WM. All tensors with dipy (same fit for every method);
               lobeinr tensor = measured b0 + predicted diffusion-weighted volumes (the paper's rule).
  fodf         ACC (l >= 1) vs reference WM fODF, WM. lobeinr = 2-tissue MSMT-CSD refit of predicted_full with the
               input responses (the paper's refit readout).
  fixel        fod2fixel (defaults, threshold 0.1) in WM, matched to the reference within 25 deg with the paper's
               code (needlet_v14/fixel_val_v14.py, unchanged): false fixels / WM voxel, recall, angular error.
  roi          JHU labels (CC genu / body / splenium, fornix, ALIC, ACR) warped to subject space via
               reference FA -> FMRIB58 (flirt + fnirt); per ROI mean FA and mean fiber density (WM fODF l = 0).
Across subjects (work/pilot_scores.json, work/pilot_summary.md):
  - every measure by group (SCHZ vs CONTROL)
  - Spearman rho across the 8 subjects of each ROI value, method vs reference
  - SCHZ - CONTROL difference per ROI, method vs reference (sign agreement), descriptive only
Usage: $PY scripts/06_score_pilot.py [--nproc 4]
"""
import argparse
import json
import os
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.stats import spearmanr

L = Path(os.environ["L"])
W = Path(os.environ["W"])  # experiment: output root from env.sh
# RUN=<name> scores runs/<name>; every per-run output gets the suffix _<name> (default r2b_ss: original names)
RUN = os.environ.get("RUN", "r2b_ss")
SFX = "" if RUN == "r2b_ss" else "_" + RUN
FSL = Path(os.environ["FSLDIR"])
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "shared/needlet_v14"))
from fixel_val_v14 import fixels, metrics  # noqa: E402

ROIS = {"CC_genu": [3], "CC_body": [4], "CC_splenium": [5], "fornix": [6], "ALIC": [17, 18], "ACR": [23, 24]}
METHODS = ("dti6", "csd6", "lobeinr")
ri = lambda p: [int(x) for x in Path(p).read_text().replace("\n", ",").split(",") if x.strip()]  # noqa: E731


def sh(cmd):
    subprocess.run([str(c) for c in cmd], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def load(p):
    return np.asarray(nib.load(str(p)).dataobj, dtype=np.float32)


def tensor(data, bval, bvec, mask):
    from dipy.core.gradients import gradient_table
    from dipy.reconst.dti import TensorModel
    gt = gradient_table(bval, bvecs=bvec.T if bvec.shape[0] == 3 else bvec, b0_threshold=50)
    return TensorModel(gt, fit_method="WLS").fit(data, mask=mask)


def acc(a, b):
    a, b = a[..., 1:], b[..., 1:]
    return float(np.mean((a * b).sum(-1) / np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-12)))


def score(s):
    from dipy.core.gradients import gradient_table
    D, F, O = W / s, W / s / "fits", W / s / "score"
    O.mkdir(exist_ok=True)
    run, st = D / "runs" / RUN, D / "staged/ss1000"
    out = {"subject": s}

    # ---------------- reference tensor, WM mask
    rimg = nib.load(str(D / "ref/dwi.nii.gz"))
    rdat, rbv, rbc = load(D / "ref/dwi.nii.gz"), np.loadtxt(D / "ref/dwi.bval"), np.loadtxt(D / "ref/dwi.bvec")
    brain = (load(D / "ref/mask.nii.gz") > 0) & (load(D / "input/mask.nii.gz") > 0)
    rt = tensor(rdat, rbv, rbc, brain)
    fa_ref, md_ref = np.nan_to_num(rt.fa), np.nan_to_num(rt.md)
    wm = brain & (fa_ref > 0.2)
    for nm, im in (("wm.nii.gz", wm.astype(np.uint8)), ("fa_ref.nii.gz", fa_ref.astype(np.float32))):
        if not (SFX and (O / nm).exists()):
            nib.save(nib.Nifti1Image(im, rimg.affine), str(O / nm))
    out["n_wm"] = int(wm.sum())

    # ---------------- 6-direction tensor (b0 + train only)
    inp = ri(D / "input/input_indices.txt")
    keep = [inp.index(i) for i in sorted(ri(D / "input/b0_indices.txt") + ri(D / "input/train_indices.txt"))]
    idat, ibv, ibc = load(D / "input/dwi.nii.gz"), np.loadtxt(D / "input/dwi.bval"), np.loadtxt(D / "input/dwi.bvec")
    t6 = tensor(idat[..., keep], ibv[keep], ibc[:, keep], brain)

    # ---------------- LobeINR prediction (staged order)
    sbv, sbc = np.loadtxt(st / "dwmri.bval"), np.loadtxt(st / "dwmri.bvec")
    meas, pred = load(st / "dwmri.nii.gz"), load(run / "predicted_full.nii.gz")
    assert pred.shape == meas.shape, (pred.shape, meas.shape)
    te = ri(st / "test_indices_ss1000.txt")
    b0s = np.where(sbv < 50)[0]
    pin = pred.copy()
    pin[..., b0s] = meas[..., b0s]                          # measured b0 + predicted DW volumes
    tl = tensor(pin, sbv, sbc, brain)

    # ---------------- signal: attenuation NRMSE on the 56 unseen directions
    # measured attenuation = reference-chain test volume / reference-chain b0; predicted = predicted test / predicted b0
    # (s0.nii.gz is in the network's normalized units, so it is not used). Voxels with a near-zero b0 are dropped.
    rb0 = rdat[..., rbv < 50].mean(-1)
    pb0 = pred[..., b0s].mean(-1)
    ok = wm & (rb0 > 0.2 * np.median(rb0[wm])) & (pb0 > 0.2 * np.median(pb0[wm]))
    m_att = np.clip(meas[..., te][ok] / rb0[ok][:, None], 0, 2)
    l_att = np.clip(pred[..., te][ok] / pb0[ok][:, None], 0, 2)
    gt = gradient_table(sbv[te], bvecs=sbc[:, te].T, b0_threshold=50)
    d_att = np.clip(t6.predict(gt, S0=1.0)[ok], 0, 2)
    nr = lambda p: float(np.linalg.norm(p - m_att) / np.linalg.norm(m_att))  # noqa: E731
    out["signal_nrmse"] = {"dti6": nr(d_att), "lobeinr": nr(l_att)}
    out["n_signal_vox"] = int(ok.sum())

    # ---------------- DTI errors
    fa = {"dti6": np.nan_to_num(t6.fa), "lobeinr": np.nan_to_num(tl.fa)}
    md = {"dti6": np.nan_to_num(t6.md), "lobeinr": np.nan_to_num(tl.md)}
    out["fa_mae"] = {k: float(np.abs(v - fa_ref)[wm].mean()) for k, v in fa.items()}
    out["md_mae"] = {k: float(np.abs(v - md_ref)[wm].mean()) for k, v in md.items()}
    # experiment: signed bias (method - reference) and mean FA in WM
    out["fa_bias"] = {k: float((v - fa_ref)[wm].mean()) for k, v in fa.items()}
    out["md_bias"] = {k: float((v - md_ref)[wm].mean()) for k, v in md.items()}
    out["fa_mean_wm"] = {"ref": float(fa_ref[wm].mean()), **{k: float(v[wm].mean()) for k, v in fa.items()}}

    # ---------------- fODFs: lobeinr refit (2-tissue, input responses), csd6, reference
    fod = {"ref": F / "ref/csd/wmfod.nii.gz", "csd6": F / "input/csd/wmfod.nii.gz", "lobeinr": O / f"lobeinr_wmfod{SFX}.nii.gz"}
    if not fod["lobeinr"].exists():
        sh(["dwi2fod", "msmt_csd", run / "predicted_full.nii.gz", "-fslgrad", st / "dwmri.bvec", st / "dwmri.bval",
            st / "wm.txt", fod["lobeinr"], st / "csf.txt", O / f"lobeinr_csf{SFX}.nii.gz", "-lmax", "8,0",
            "-mask", D / "input/mask.nii.gz", "-nthreads", "4", "-quiet", "-force"])
    sh_ = {k: load(p) for k, p in fod.items()}
    out["fodf_acc"] = {k: acc(sh_[k][wm], sh_["ref"][wm]) for k in ("csd6", "lobeinr")}

    # ---------------- fixels (paper code)
    fx = {k: fixels(p, O / "wm.nii.gz", O / f"fixels_{k}{SFX}") for k, p in fod.items()}
    sel = np.ones(int(wm.sum()), bool)
    out["fixel"] = {k: metrics(fx["ref"], fx[k], sel) for k in ("csd6", "lobeinr")}
    out["fixel"]["ref_fixels_per_vox"] = float(fx["ref"]["count"].mean())

    # ---------------- ROIs: JHU labels in subject space (reference FA -> FMRIB58)
    lab = O / "jhu_labels.nii.gz"
    if not lab.exists():
        std = FSL / "data/standard/FMRIB58_FA_1mm.nii.gz"
        sh(["flirt", "-in", O / "fa_ref.nii.gz", "-ref", std, "-omat", O / "aff.mat", "-dof", "12"])
        sh(["fnirt", f"--in={O / 'fa_ref.nii.gz'}", f"--aff={O / 'aff.mat'}", f"--cout={O / 'warp'}",
            f"--config={FSL / 'etc/flirtsch/FA_2_FMRIB58_1mm.cnf'}"])
        sh(["invwarp", "-w", O / "warp", "-o", O / "iwarp", "-r", O / "fa_ref.nii.gz"])
        sh(["applywarp", "-i", FSL / "data/atlases/JHU/JHU-ICBM-labels-1mm.nii.gz", "-r", O / "fa_ref.nii.gz",
            "-w", O / "iwarp", "-o", lab, "--interp=nn"])
    labels = load(lab).astype(int)
    fa_all = {"ref": fa_ref, **fa}
    fd_all = {"ref": sh_["ref"][..., 0], "csd6": sh_["csd6"][..., 0], "lobeinr": sh_["lobeinr"][..., 0]}
    roi = {}
    for name, ids in ROIS.items():
        r = np.isin(labels, ids) & brain
        roi[name] = {"n_vox": int(r.sum()),
                     "fa": {k: float(v[r].mean()) for k, v in fa_all.items()},
                     "fd": {k: float(v[r].mean()) for k, v in fd_all.items()}}
    out["roi"] = roi
    (O / f"metrics{SFX}.json").write_text(json.dumps(out, indent=1))
    return out


def summary(res, subs):
    dx = {x["id"]: x["diagnosis"] for x in subs}
    g = lambda d, k: [r for r in res if dx[r["subject"]] == d]  # noqa: E731
    rows = [("signal NRMSE (unseen dirs)", "signal_nrmse", ("dti6", "lobeinr")),
            ("FA abs error", "fa_mae", ("dti6", "lobeinr")),
            ("MD abs error", "md_mae", ("dti6", "lobeinr")),
            ("fODF ACC", "fodf_acc", ("csd6", "lobeinr"))]
    md = ["# LA5c pilot scores", "", f"{len(res)} subjects. Mean (SCHZ / CONTROL). Lower is better except ACC and recall.",
          "", "## 1. Integrity and 2. nothing invented", "", "| Measure | Method | All | SCHZ | CONTROL |", "|---|---|---|---|---|"]
    tab = {}
    for lab_, key, ms in rows:
        for m in ms:
            v = {d: [r[key][m] for r in g(d, None)] for d in ("SCHZ", "CONTROL")}
            a = v["SCHZ"] + v["CONTROL"]
            tab[f"{key}.{m}"] = v
            md.append(f"| {lab_} | {m} | {np.mean(a):.4f} | {np.mean(v['SCHZ']):.4f} | {np.mean(v['CONTROL']):.4f} |")
    for lab_, key in (("false fixels / WM voxel", "method_false_fixels_per_vox"), ("reference fixels recovered", "ref_fixels_matched"),
                      ("angular error (deg)", "ang_err_mean")):
        for m in ("csd6", "lobeinr"):
            v = {d: [r["fixel"][m][key] for r in g(d, None)] for d in ("SCHZ", "CONTROL")}
            a = v["SCHZ"] + v["CONTROL"]
            tab[f"fixel.{key}.{m}"] = v
            md.append(f"| {lab_} | {m} | {np.mean(a):.3f} | {np.mean(v['SCHZ']):.3f} | {np.mean(v['CONTROL']):.3f} |")
    md += ["", "## 3. Between-subject order and group direction (descriptive, n = 4 + 4)", "",
           "Spearman rho across subjects of each ROI value, method vs reference; and SCHZ - CONTROL mean difference.", "",
           "| ROI | measure | method | rho vs ref | SCHZ-CON (method) | SCHZ-CON (ref) | same sign |", "|---|---|---|---|---|---|---|"]
    rank = {}
    for name in ROIS:
        for meas, ms in (("fa", ("dti6", "lobeinr")), ("fd", ("csd6", "lobeinr"))):
            ref = np.array([r["roi"][name][meas]["ref"] for r in res])
            isz = np.array([dx[r["subject"]] == "SCHZ" for r in res])
            dref = ref[isz].mean() - ref[~isz].mean()
            for m in ms:
                x = np.array([r["roi"][name][meas][m] for r in res])
                rho = float(spearmanr(x, ref)[0])
                dm = x[isz].mean() - x[~isz].mean()
                rank[f"{name}.{meas}.{m}"] = dict(rho=rho, diff=float(dm), diff_ref=float(dref), same_sign=bool(np.sign(dm) == np.sign(dref)))
                md.append(f"| {name} | {meas.upper()} | {m} | {rho:.2f} | {dm:+.4f} | {dref:+.4f} | {'yes' if np.sign(dm) == np.sign(dref) else 'NO'} |")
    return {"per_group": tab, "roi": rank}, "\n".join(md) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nproc", type=int, default=4)
    ap.add_argument("subs", nargs="*")
    a = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import cohort  # full_cohort_subjects.tsv: superset of pilot_subjects.json, same diagnoses
    subs = cohort.subjects()
    if a.subs:
        subs = [x for x in subs if x["id"] in a.subs]
    ids = [x["id"] for x in subs if (W / x["id"] / "runs" / RUN / "predicted_full.nii.gz").exists()]
    missing = sorted(set(x["id"] for x in subs) - set(ids))
    if missing:
        print("not fitted yet, skipped:", missing)
    with Pool(a.nproc) as p:
        res = p.map(score, ids)
    agg, md = summary(res, [x for x in subs if x["id"] in ids])
    (W / f"scores{SFX}.json").write_text(json.dumps({"subjects": res, "summary": agg}, indent=1))
    (W / f"summary{SFX}.md").write_text(md)
    print(md)
