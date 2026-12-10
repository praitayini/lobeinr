"""Group difference (SCHZ - CONTROL) per JHU ROI for FA and fiber density (FD = WM fODF l=0), per method, against the
reference, for one work root $W (one direction count). Same ROIs, tensor fit (dipy WLS) and FD definition as
06_score_pilot.py. Methods: dti (b0 + train dirs), csd (2-tissue MSMT-CSD on b0 + train), lobeinr (measured b0 +
predicted DW for FA; 2-tissue refit of predicted_full with the input responses for FD) when runs/<RUN>/ exists, and
with INR=1 also inr (INR-MSMT-CSD single shell: FA and FD defined exactly as for lobeinr; the refit is
score/inr_wmfod.nii.gz, the same file and command as 07_score_claims.py).
Per subject cache: score/groupdiff[_RUN][CTAG].json. Summary: $W/groupdiff[_RUN][CTAG].json
Summary statistics (groupstats.py): per ROI x measure x method, unadjusted (diff, Cohen's d, t, p, permutation p) and
adjusted for age and sex (OLS group beta, t, p, covariate-adjusted d = beta / residual SD, Freedman-Lane permutation p),
BH-FDR over the 6 ROIs; per-subject WM FA error (MAE, bias) vs group, unadjusted and adjusted.
Subjects and covariates: full_cohort_subjects.tsv (cohort.py; same diagnoses as pilot_subjects.json).
Usage: W=... [RUN=r2b_ss] [INR=1] [CTAG=_cov] $PY scripts/08_groupdiff.py sub-... (all subjects of the comparison)"""
import json
import os
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from dipy.core.gradients import gradient_table
from dipy.reconst.dti import TensorModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cohort  # noqa: E402
import groupstats as gs  # noqa: E402

L, W = Path(os.environ["L"]), Path(os.environ["W"])
RUN = os.environ.get("RUN", "r2b_ss")
SFX = "" if RUN == "r2b_ss" else "_" + RUN
CTAG = os.environ.get("CTAG", "")
WITH_INR = os.environ.get("INR", "0") == "1"
ROIS = {"CC_genu": [3], "CC_body": [4], "CC_splenium": [5], "fornix": [6], "ALIC": [17, 18], "ACR": [23, 24]}
ld = lambda p: np.asarray(nib.load(str(p)).dataobj, dtype=np.float32)  # noqa: E731
ri = lambda p: [int(x) for x in Path(p).read_text().replace("\n", ",").split(",") if x.strip()]  # noqa: E731


def fa_of(d, bv, bc, m):
    return np.nan_to_num(TensorModel(gradient_table(bv, bvecs=bc.T, b0_threshold=50), fit_method="WLS").fit(d, mask=m).fa)


def refit(D, O, pred, fo, csf):
    st = D / "staged/ss1000"
    if not fo.exists():
        subprocess.run([str(c) for c in ["dwi2fod", "msmt_csd", pred, "-fslgrad", st / "dwmri.bvec", st / "dwmri.bval",
                        st / "wm.txt", fo, st / "csf.txt", csf, "-lmax", "8,0",
                        "-mask", D / "input/mask.nii.gz", "-nthreads", "4", "-quiet", "-force"]], check=True)
    return ld(fo)[..., 0]


def subject(s):
    D, O = W / s, W / s / "score"
    cache = O / f"groupdiff{SFX}{CTAG}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    brain = (ld(D / "ref/mask.nii.gz") > 0) & (ld(D / "input/mask.nii.gz") > 0)
    fr = fa_of(ld(D / "ref/dwi.nii.gz"), np.loadtxt(D / "ref/dwi.bval"), np.loadtxt(D / "ref/dwi.bvec"), brain)
    wm = brain & (fr > 0.2)
    inp = ri(D / "input/input_indices.txt")
    keep = [inp.index(i) for i in sorted(ri(D / "input/b0_indices.txt") + ri(D / "input/train_indices.txt"))]
    ibv, ibc = np.loadtxt(D / "input/dwi.bval"), np.loadtxt(D / "input/dwi.bvec")
    fa = {"ref": fr, "dti": fa_of(ld(D / "input/dwi.nii.gz")[..., keep], ibv[keep], ibc[:, keep], brain)}
    fd = {"ref": ld(D / "fits/ref/csd/wmfod.nii.gz")[..., 0], "csd": ld(D / "fits/input/csd/wmfod.nii.gz")[..., 0]}
    st = D / "staged/ss1000"
    bv, bc = np.loadtxt(st / "dwmri.bval"), np.loadtxt(st / "dwmri.bvec")
    b0 = bv < 50
    runs = {"lobeinr": (D / "runs" / RUN, O / f"lobeinr_wmfod{SFX}.nii.gz", O / f"lobeinr_csf{SFX}.nii.gz")}
    if WITH_INR:
        runs["inr"] = (D / "runs/inr_msmtcsd_ss", O / "inr_wmfod.nii.gz", O / "inr_csf.nii.gz")
    for k, (run, fo, csf) in runs.items():
        if (run / "predicted_full.nii.gz").exists():
            x = ld(run / "predicted_full.nii.gz")
            x[..., b0] = ld(st / "dwmri.nii.gz")[..., b0]
            fa[k] = fa_of(x, bv, bc, brain)
            fd[k] = refit(D, O, run / "predicted_full.nii.gz", fo, csf)
    lab = ld(O / "jhu_labels.nii.gz").astype(int)
    out = {"subject": s, "roi": {}, "fa_mae": {}, "fa_bias": {}}
    for k in fa:
        if k != "ref":
            out["fa_mae"][k] = float(np.abs(fa[k] - fr)[wm].mean())
            out["fa_bias"][k] = float((fa[k] - fr)[wm].mean())
    for n, ids in ROIS.items():
        r = np.isin(lab, ids) & brain
        out["roi"][n] = {"n_vox": int(r.sum()), "fa": {k: float(v[r].mean()) for k, v in fa.items()},
                         "fd": {k: float(v[r].mean()) for k, v in fd.items()}}
    cache.write_text(json.dumps(out, indent=1))
    return out


def d_of(a, b):
    a, b = np.asarray(a), np.asarray(b)
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / sp) if sp > 0 else float("nan")


subs = {x["id"]: x for x in cohort.subjects()}
dx = {k: v["diagnosis"] for k, v in subs.items()}
res = [subject(s) for s in sys.argv[1:]]
summ = {"n": {g: sum(dx[r["subject"]] == g for r in res) for g in ("SCHZ", "CONTROL")}, "roi": {}, "err": {}}
for meas in ("fa", "fd"):
    for n in ROIS:
        for k in res[0]["roi"][n][meas]:
            v = {g: [r["roi"][n][meas][k] for r in res if dx[r["subject"]] == g] for g in ("SCHZ", "CONTROL")}
            summ["roi"][f"{n}.{meas}.{k}"] = {"diff": float(np.mean(v["SCHZ"]) - np.mean(v["CONTROL"])), "d": d_of(v["SCHZ"], v["CONTROL"])}
for key in ("fa_mae", "fa_bias"):
    for k in res[0][key]:
        summ["err"][f"{key}.{k}"] = {g: float(np.mean([r[key][k] for r in res if dx[r["subject"]] == g])) for g in ("SCHZ", "CONTROL")}

# covariate model (age, sex) + unadjusted, permutation p, BH-FDR over the 6 ROIs (added keys; the ones above are unchanged)
if len(res) >= 6:
    ids = [r["subject"] for r in res]
    g = np.array([dx[s] == "SCHZ" for s in ids], float)
    age = np.array([subs[s]["age"] for s in ids])
    sex = np.array([subs[s]["sex"] == "M" for s in ids], float)
    P = gs.perms(len(ids))
    st = {"model": "y ~ group(SCHZ=1) [+ age + sex(M=1)]; d_adj = beta / residual SD; p_perm: 5000 permutations "
                   "(adjusted: Freedman-Lane); q: BH-FDR over the 6 ROIs (on p_perm)", "roi": {}, "err": {},
          "covariates": {"age_mean": {k: float(age[g == (k == "SCHZ")].mean()) for k in ("SCHZ", "CONTROL")},
                         "male_frac": {k: float(sex[g == (k == "SCHZ")].mean()) for k in ("SCHZ", "CONTROL")}}}
    for meas in ("fa", "fd"):
        for k in res[0]["roi"]["CC_genu"][meas]:
            for mdl in ("unadj", "adj"):
                rows = {}
                for n in ROIS:
                    y = np.array([r["roi"][n][meas][k] for r in res])
                    rows[n] = gs.group_test(y, g, *((age, sex) if mdl == "adj" else (None, None)), P=P)
                q = gs.bh([rows[n]["p_perm"] for n in ROIS])
                for n, qq in zip(ROIS, q):
                    rows[n]["q_perm"] = qq
                    st["roi"][f"{n}.{meas}.{k}.{mdl}"] = rows[n]
    for key in ("fa_mae", "fa_bias"):
        for k in res[0][key]:
            y = np.array([r[key][k] for r in res])
            st["err"][f"{key}.{k}"] = {"unadj": gs.group_test(y, g, P=P), "adj": gs.group_test(y, g, age, sex, P=P)}
    summ["stats"] = st
(W / f"groupdiff{SFX}{CTAG}.json").write_text(json.dumps({"subjects": res, "summary": summ}, indent=1))
print(json.dumps(summ["err"], indent=1))
