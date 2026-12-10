"""Copy of 07b_claims_consensus.py for the FULL COHORT: the consensus is built from the 38-direction reference
instead of the pilot's 56-direction one, so every subject (pilot and new) uses the same definition.
Reference = W/<sub>/fits/ref/csd/wmfod.nii.gz (38-dir, = 07_score_claims.py's reference), WM = W/<sub>/score/wm.nii.gz
(38-dir ref FA > 0.2, 06). A reference fixel (fod2fixel thr 0.1) is 'consensus' if both independent 19-dir halves
(ref_halves38.py) have a fixel within 25 deg (fixel_val_v14.match). A reference 2nd fibre (sharp peaks, as 07) is
consensus if both halves have a distinct 2nd lobe within 20 deg of it.
Per method (inputs from W = full/n06_d0: no denoising; LobeINR = runs/<RUN>), fod2fixel sweep THR:
  false_any      method fixels matching no reference fixel at all (= paper metric vs this reference)
  false_cons     method fixels matching no consensus fixel
  rec_cons       fraction of consensus reference fixels matched
  rec2 / rec2w   2nd-fibre recall on consensus crossings (all / weak = ref lobe2/lobe1 < 0.4)
Matched: LobeINR rec2w interpolated at INR's and CSD's false_any (thr 0.1).
Thresholds (25 / 20 deg) are kept from 07b; ref_halves38 reports half-vs-half agreement for the 19-dir halves.
Usage: W=... RUN=r2b_ss_steps $PY scripts/07c_claims_consensus38.py sub-...  -> <sub>/score/claims_consensus38h[_RUN].json"""
import json
import os
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
import score as base  # noqa: E402
from fixel_val_v14 import match  # noqa: E402

fe = base.fe
L, W = Path(os.environ["L"]), Path(os.environ["W"])
# RUN=<name>: LobeINR fODF score/lobeinr_wmfod_<name>.nii.gz; outputs claims_cons_work_<name>/, claims_consensus_<name>.json
RUN = os.environ.get("RUN", "r2b_ss")
SFX = "" if RUN == "r2b_ss" else "_" + RUN
THR = (0.02, 0.04, 0.06, 0.08, 0.1, 0.12, 0.15, 0.2, 0.25, 0.3, 0.4)
ld = lambda p: np.asarray(nib.load(str(p)).dataobj, dtype=np.float32)  # noqa: E731
ang = lambda x, r: np.rad2deg(np.arccos(np.clip(np.abs(np.einsum("nkc,nc->nk", x, r)), 0, 1)))  # noqa: E731

for s in sys.argv[1:]:
    D = W / s
    O, H = D / "score", L / "ref_halves38" / s
    wmp = O / "wm.nii.gz"
    wm = ld(wmp) > 0
    work = O / f"claims_cons38h_work{SFX}"
    rf = {"full": D / "fits/ref/csd/wmfod.nii.gz", "A": H / "wmfod_A.nii.gz", "B": H / "wmfod_B.nii.gz"}
    fx = {k: fe.f2f(p, wmp, wm, work / f"ref_{k}", 0.1, 6) for k, p in rf.items()}
    rv = fx["full"]["afd"] > 0
    cons = rv.copy()
    for h in ("A", "B"):
        mi, _ = match(fx["full"]["dirs"], rv, fx[h]["dirs"], fx[h]["afd"] > 0)
        cons &= mi >= 0
    analyse, CUT = base._diag()
    vox = np.flatnonzero(wm.ravel())[::3]
    pk = {k: analyse(np.nan_to_num(ld(p).reshape(-1, 45)[vox])) for k, p in rf.items()}
    d0 = np.nan_to_num(pk["full"]["dirs"])
    sep = np.rad2deg(np.arccos(np.clip(np.abs(np.einsum("nc,nc->n", d0[:, 0], d0[:, 1])), 0, 1)))
    cross = (pk["full"]["amps"][:, 1] > CUT) & (sep > 30)
    for h in ("A", "B"):
        xd, ok = np.nan_to_num(pk[h]["dirs"]), pk[h]["amps"] > CUT
        a1 = np.where(ok, ang(xd, d0[:, 0]), 90)
        a2 = np.where(ok, ang(xd, d0[:, 1]), 90)
        cross &= (a2.min(1) < 20) & (a2.argmin(1) != a1.argmin(1))
    weak = (pk["full"]["amps"][cross, 1] / np.maximum(pk["full"]["amps"][cross, 0], 1e-6)) < 0.4
    cross_all = (pk["full"]["amps"][:, 1] > CUT) & (sep > 30)
    rd = d0[:, :2][cross]
    idx = np.arange(int(wm.sum()))[::3]
    fods = {"csd6": D / "fits/input/csd/wmfod.nii.gz", "inr": O / "inr_wmfod.nii.gz", "lobeinr": O / f"lobeinr_wmfod{SFX}.nii.gz"}
    out = {"subject": s, "ref_fixels_per_vox": float(rv.sum(1).mean()), "cons_fixels_per_vox": float(cons.sum(1).mean()),
           "ref_cross": int(cross_all.sum()), "cons_cross": int(cross.sum()), "cons_weak": int(weak.sum()), "thr": list(THR), "sweep": {}}
    fods = {k: v for k, v in fods.items() if k in os.environ.get("METHODS", "csd6,inr,lobeinr").split(",")}
    for m, fp in fods.items():
        pts = []
        for t in THR:
            met = fe.f2f(fp, wmp, wm, work / m, t, 6)
            mv = met["afd"] > 0
            mi_r, _ = match(met["dirs"], mv, fx["full"]["dirs"], rv)
            ci = np.where(cons, 1, 0)
            mi_c, _ = match(met["dirs"], mv, fx["full"]["dirs"], cons)
            mi_rc, _ = match(fx["full"]["dirs"], cons, met["dirs"], mv)
            xd, okm = met["dirs"][idx][cross], met["afd"][idx][cross] > 0
            a1 = np.where(okm, ang(xd, rd[:, 0]), 90)
            a2 = np.where(okm, ang(xd, rd[:, 1]), 90)
            got = (a2.min(1) < 20) & (a2.argmin(1) != a1.argmin(1))
            pts.append({"false_any": float((mv & (mi_r < 0)).sum(1).mean()), "false_cons": float((mv & (mi_c < 0)).sum(1).mean()),
                        "rec_cons": float((mi_rc >= 0)[cons].mean()), "rec2": float(got.mean()), "rec2w": float(got[weak].mean())})
        out["sweep"][m] = {k: [p[k] for p in pts] for k in pts[0]}
    i0 = THR.index(0.1)
    out["default"] = {m: {k: v[i0] for k, v in out["sweep"][m].items()} for m in fods}
    sl = out["sweep"]["lobeinr"]
    xs, ys = np.array(sl["false_any"]), np.array(sl["rec2w"])
    o = np.argsort(xs)
    out["matched"] = {k: {"at_false": out["default"][k]["false_any"], "lobeinr_rec2w": float(np.interp(out["default"][k]["false_any"], xs[o], ys[o])),
                          "other_rec2w": out["default"][k]["rec2w"], "in_range": bool(xs.min() <= out["default"][k]["false_any"] <= xs.max())}
                      for k in ("inr", "csd6") if k in fods}
    (O / f"claims_consensus38h{SFX}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("subject", "ref_fixels_per_vox", "cons_fixels_per_vox", "ref_cross", "cons_cross", "cons_weak", "default", "matched")}))
