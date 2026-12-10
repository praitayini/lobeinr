"""Paper claims on LA5c, per subject: the MIDL scorer's fixel functions (fe.f2f / fe.score from b_midl/final_eval,
sharp-reference peaks from midl_paper/eval/score.py _diag, rec2 as lobeinr_dircount_invivo/code/score_dc.py), imported
unchanged, applied to LA5c files.
  methods  csd6     2-tissue MSMT-CSD on b0 + 6 train (fits/input/csd/wmfod.nii.gz)
           inr      INR-MSMT-CSD single shell, refit of predicted_full (2-tissue, input responses) like the paper
           lobeinr  LobeINR refit (score/lobeinr_wmfod.nii.gz, made by 06_score_pilot.py)
  reference fits/ref/csd/wmfod.nii.gz (b=1000 2-tissue CSD) or REF_FOD env; WM = score/wm.nii.gz (ref FA > 0.2)
  per method, fod2fixel -fmls_peak_value sweep THR: WM false fixels / voxel, F1, lobe-2 recall all / weak (ref 2nd lobe
  within 20 deg on every 3rd WM voxel; weak = ref lobe2/lobe1 < 0.4). Default = 0.1. Matched: LobeINR weak recall
  interpolated (linear in false/vox) at INR's and at MSMT-CSD's false/vox at 0.1 (paper P2).
  inr extras: FA bias / MAE (measured b0 + predicted DW), signal NRMSE on unseen dirs, fODF ACC (l >= 1).
Usage: W=... $PY scripts/07_score_claims.py <sub> [--methods csd6,inr,lobeinr] [--tag name]  -> score/claims[_tag].json"""
import argparse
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
THR = (0.02, 0.04, 0.06, 0.08, 0.1, 0.12, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5)
W = Path(os.environ["W"])
# RUN=<name>: LobeINR fODF from score/lobeinr_wmfod_<name>.nii.gz (made by 06/08 with the same RUN); --tag defaults to <name>
RUN = os.environ.get("RUN", "r2b_ss")
SFX = "" if RUN == "r2b_ss" else "_" + RUN
ri = lambda p: [int(x) for x in Path(p).read_text().replace("\n", ",").split(",") if x.strip()]  # noqa: E731
ld = lambda p: np.asarray(nib.load(str(p)).dataobj, dtype=np.float32)  # noqa: E731


def acc(a, b):
    a, b = a[..., 1:], b[..., 1:]
    return float(np.mean((a * b).sum(-1) / np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-12)))


def inr_extras(D, O, fod_inr, fod_ref, wm, brain):
    from dipy.core.gradients import gradient_table
    from dipy.reconst.dti import TensorModel
    st, run = D / "staged/ss1000", D / "runs/inr_msmtcsd_ss"
    bv, bc = np.loadtxt(st / "dwmri.bval"), np.loadtxt(st / "dwmri.bvec")
    meas, pred = ld(st / "dwmri.nii.gz"), ld(run / "predicted_full.nii.gz")
    b0 = np.where(bv < 50)[0]
    te = ri(st / "test_indices_ss1000.txt")
    x = pred.copy(); x[..., b0] = meas[..., b0]
    fa_ref = ld(O / "fa_ref.nii.gz")
    t = TensorModel(gradient_table(bv, bvecs=bc.T, b0_threshold=50), fit_method="WLS").fit(x, mask=brain)
    fa = np.nan_to_num(t.fa)
    rdat, rbv = ld(D / "ref/dwi.nii.gz"), np.loadtxt(D / "ref/dwi.bval")
    rb0, mb0 = rdat[..., rbv < 50].mean(-1), meas[..., b0].mean(-1)
    ok = wm & (rb0 > 0.2 * np.median(rb0[wm])) & (mb0 > 0.2 * np.median(mb0[wm]))
    m_att = np.clip(meas[..., te][ok] / rb0[ok][:, None], 0, 2)
    p_att = np.clip(pred[..., te][ok] / mb0[ok][:, None], 0, 2)
    return {"fa_mae": float(np.abs(fa - fa_ref)[wm].mean()), "fa_bias": float((fa - fa_ref)[wm].mean()),
            "signal_nrmse": float(np.linalg.norm(p_att - m_att) / np.linalg.norm(m_att)),
            "fodf_acc": acc(ld(fod_inr)[wm], ld(fod_ref)[wm])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sub")
    ap.add_argument("--methods", default="csd6,inr,lobeinr")
    ap.add_argument("--tag", default=SFX[1:])
    ap.add_argument("--nt", type=int, default=4)
    a = ap.parse_args()
    D = W / a.sub
    O = D / "score"
    wmp = O / "wm.nii.gz"
    wm = ld(wmp) > 0
    brain = (ld(D / "ref/mask.nii.gz") > 0) & (ld(D / "input/mask.nii.gz") > 0)
    ref_fod = Path(os.environ.get("REF_FOD", D / "fits/ref/csd/wmfod.nii.gz"))
    st = D / "staged/ss1000"
    fods = {"csd6": D / "fits/input/csd/wmfod.nii.gz", "lobeinr": O / f"lobeinr_wmfod{SFX}.nii.gz", "inr": O / "inr_wmfod.nii.gz"}
    ms = a.methods.split(",")
    if "inr" in ms and not fods["inr"].exists():
        run = D / "runs/inr_msmtcsd_ss"
        subprocess.run([str(c) for c in ["dwi2fod", "msmt_csd", run / "predicted_full.nii.gz", "-fslgrad", st / "dwmri.bvec",
                        st / "dwmri.bval", st / "wm.txt", fods["inr"], st / "csf.txt", O / "inr_csf.nii.gz", "-lmax", "8,0",
                        "-mask", D / "input/mask.nii.gz", "-nthreads", str(a.nt), "-quiet", "-force"]], check=True)
    work = O / f"claims_work{('_' + a.tag) if a.tag else ''}"
    ref = fe.f2f(ref_fod, wmp, wm, work / "ref", 0.1, a.nt)
    analyse, CUT = base._diag()
    vox = np.flatnonzero(wm.ravel())[::3]
    r = analyse(np.nan_to_num(ld(ref_fod).reshape(-1, 45)[vox]))
    d0 = np.nan_to_num(r["dirs"])
    sep = np.rad2deg(np.arccos(np.clip(np.abs(np.einsum("nc,nc->n", d0[:, 0], d0[:, 1])), 0, 1)))
    cross = (r["amps"][:, 1] > CUT) & (sep > 30)
    weak = (r["amps"][cross, 1] / np.maximum(r["amps"][cross, 0], 1e-6)) < 0.4
    rd = d0[:, :2][cross]
    idx = np.arange(int(wm.sum()))[::3]

    def rec2(met):
        xd, ok = met["dirs"][idx][cross], met["afd"][idx][cross] > 0
        a1 = np.where(ok, np.rad2deg(np.arccos(np.clip(np.abs(np.einsum("nkc,nc->nk", xd, rd[:, 0])), 0, 1))), 90)
        a2 = np.where(ok, np.rad2deg(np.arccos(np.clip(np.abs(np.einsum("nkc,nc->nk", xd, rd[:, 1])), 0, 1))), 90)
        got = (a2.min(1) < 20) & (a2.argmin(1) != a1.argmin(1))
        return {"lobe2_rec": float(got.mean()), "lobe2_rec_weak": float(got[weak].mean())}

    out = {"subject": a.sub, "ref_fod": str(ref_fod), "ref_fixels_per_vox": float(ref["count"].mean()),
           "n_cross": int(cross.sum()), "n_weak": int(weak.sum()), "thr": list(THR), "sweep": {}}
    for mth in ms:
        pts = []
        for t in THR:
            met = fe.f2f(fods[mth], wmp, wm, work / mth, t, a.nt)
            s = fe.score(ref, met)
            pts.append({"wm_false": s["wm"]["method_false_fixels_per_vox"], "f1": s["wm"]["fixel_f1"], **rec2(met)})
        out["sweep"][mth] = {k: [p[k] for p in pts] for k in pts[0]}
    i0 = THR.index(0.1)
    out["default"] = {m: {k: v[i0] for k, v in out["sweep"][m].items()} for m in ms}
    if "lobeinr" in ms:
        sl = out["sweep"]["lobeinr"]
        xs, ys = np.array(sl["wm_false"]), np.array(sl["lobe2_rec_weak"])
        o = np.argsort(xs)
        out["matched"] = {}
        for other in ("inr", "csd6"):
            if other in ms:
                x0 = out["default"][other]["wm_false"]
                out["matched"][other] = {"at_false": x0, "lobeinr_weak": float(np.interp(x0, xs[o], ys[o])),
                                         "other_weak": out["default"][other]["lobe2_rec_weak"],
                                         "in_range": bool(xs.min() <= x0 <= xs.max())}
    if "inr" in ms and (D / "runs/inr_msmtcsd_ss/predicted_full.nii.gz").exists():
        out["inr_extras"] = inr_extras(D, O, fods["inr"], ref_fod, wm, brain)
    (O / f"claims{('_' + a.tag) if a.tag else ''}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("subject", "ref_fixels_per_vox", "default")} | {"matched": out.get("matched")}, indent=1))


if __name__ == "__main__":
    main()
