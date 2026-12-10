"""BIPOLAR - CONTROL direction test (RESULTS.md section 10): do 12 / 24 input directions recover the reference's small
bipolar effect that every method loses at 6 directions?  Subjects: BIPOLAR + CONTROL, both scanners, that have the four
per-subject JSONs at EVERY requested level (same subjects at each level). Level roots: full/n06_d0, full/n12_d0, full/n24_d0.
Model per ROI (as section 8): FA ~ group(BIPOLAR = 1) + age + sex + scanner, OLS; d = beta / residual SD; Freedman-Lane
permutation p (5000); BH-FDR over the 6 ROIs. Each level is compared with its own reference values (the reference is the
same 38-direction data; ROI masks can differ slightly through the level's input brain mask).
Per level and method: same sign (of 6), median beta ratio vs reference, CC body d and p, kept / lost / invented (p < 0.05;
and after FDR), per-subject ROI FA Pearson r vs reference (median over ROIs), MAE and bias (mean over ROIs and subjects).
Usage: L=... $PY scripts/ext/14_bp_dirs.py --levels 6,12[,24] [--tag interim]  -> ext/bpdir[_tag].json, ext/tables_bpdir[_tag].md"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cohort  # noqa: E402
import groupstats as gs  # noqa: E402
import groupstats_ext as gx  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--levels", default="6,12")
ap.add_argument("--tag", default="")
a = ap.parse_args()
L = Path(os.environ["L"])
RUN = "r2b_ss_steps"
ROIS = ("CC_genu", "CC_body", "CC_splenium", "fornix", "ALIC", "ACR")
LV = [int(x) for x in a.levels.split(",")]
root = {n: L / f"full/n{n:02d}_d0" for n in LV}
info = {x["id"]: x for x in cohort.subjects()}
files = (f"metrics_{RUN}.json", f"claims_{RUN}.json", f"claims_consensus38h_{RUN}.json", f"groupdiff_{RUN}_cov.json")
cand = [s for s in info if info[s]["diagnosis"] in ("BIPOLAR", "CONTROL")]
ids = [s for s in cand if all((root[n] / s / "score" / f).exists() for n in LV for f in files)]
G = {n: {s: json.loads((root[n] / s / f"score/groupdiff_{RUN}_cov.json").read_text()) for s in ids} for n in LV}
g = np.array([info[s]["diagnosis"] == "BIPOLAR" for s in ids], float)
age = np.array([info[s]["age"] for s in ids], float)
sex = np.array([info[s]["sex"] == "M" for s in ids], float)
scn = np.array([info[s]["scanner"] == "35343" for s in ids], float)
P = gs.perms(len(ids))
mname = {"dti": "DTI", "inr": "INR-MSMT-CSD", "lobeinr": "LobeINR", "ref": "reference"}
fp = lambda p: f"{p:.1e}" if p < 1e-3 else f"{p:.3f}"  # noqa: E731
nb, nc = int(g.sum()), int((1 - g).sum())
out = {"levels": LV, "n_bipolar": nb, "n_control": nc, "n_candidates": len(cand), "subjects": ids, "by_level": {}}
md = [f"# BIPOLAR - CONTROL by input directions{' (' + a.tag + ')' if a.tag else ''}: n = {nb} BIPOLAR, {nc} CONTROL "
      f"(of 40 / 88; same subjects at every level)", "",
      "FA ~ group + age + sex + scanner; d (Freedman-Lane p, 5000); q = BH-FDR over 6 ROIs; ratio = method beta / reference beta "
      "at the same level. Kept / invented at p < 0.05 (after FDR in brackets).", ""]
for n in LV:
    st = {}
    for k in ("ref", "dti", "inr", "lobeinr"):
        rows = {r: gx.group_test([G[n][s]["roi"][r]["fa"][k] for s in ids], g, [age, sex, scn], P) for r in ROIS}
        for r, q in zip(ROIS, gs.bh([rows[r]["p_perm"] for r in ROIS])):
            rows[r]["q_perm"] = q
        st[k] = rows
    lv = {"ref": {r: st["ref"][r] for r in ROIS}, "methods": {}}
    for m in ("dti", "inr", "lobeinr"):
        rs = [st["ref"][r] for r in ROIS]; xs = [st[m][r] for r in ROIS]
        same = [np.sign(x["beta"]) == np.sign(y["beta"]) for x, y in zip(xs, rs)]
        ratio = [x["beta"] / y["beta"] for x, y in zip(xs, rs)]
        kept = sum(y["p_perm"] < .05 and x["p_perm"] < .05 and s_ for x, y, s_ in zip(xs, rs, same))
        lost = sum(y["p_perm"] < .05 and not (x["p_perm"] < .05 and s_) for x, y, s_ in zip(xs, rs, same))
        inv = sum(x["p_perm"] < .05 and not (y["p_perm"] < .05 and s_) for x, y, s_ in zip(xs, rs, same))
        kq = sum(y["q_perm"] < .05 and x["q_perm"] < .05 and s_ for x, y, s_ in zip(xs, rs, same))
        iq = sum(x["q_perm"] < .05 and not (y["q_perm"] < .05 and s_) for x, y, s_ in zip(xs, rs, same))
        v = {r: np.array([G[n][s]["roi"][r]["fa"][m] for s in ids]) for r in ROIS}
        ref = {r: np.array([G[n][s]["roi"][r]["fa"]["ref"] for s in ids]) for r in ROIS}
        lv["methods"][m] = {"same_sign": int(sum(same)), "median_ratio": float(np.median(ratio)), "ratio": dict(zip(ROIS, ratio)),
                            "cc_body": st[m]["CC_body"], "roi": {r: st[m][r] for r in ROIS},
                            "kept": kept, "lost": lost, "invented": inv, "kept_q": kq, "invented_q": iq,
                            "ref_sig": sum(y["p_perm"] < .05 for y in rs), "ref_sig_q": sum(y["q_perm"] < .05 for y in rs),
                            "r_median": float(np.median([np.corrcoef(v[r], ref[r])[0, 1] for r in ROIS])),
                            "mae": float(np.mean([np.abs(v[r] - ref[r]).mean() for r in ROIS])),
                            "bias": float(np.mean([(v[r] - ref[r]).mean() for r in ROIS]))}
    out["by_level"][str(n)] = lv
md += ["## Summary", "", "| N dirs | method | same sign | median ratio | CC body d (p) | kept | lost | invented | per-subject r | MAE | bias |",
       "|---|---|---|---|---|---|---|---|---|---|---|"]
for n in LV:
    rb = out["by_level"][str(n)]["ref"]["CC_body"]
    md.append(f"| {n} | reference | | | {rb['d']:+.2f} ({fp(rb['p_perm'])}, q {fp(rb['q_perm'])}) | | | | | | |")
    for m, o in out["by_level"][str(n)]["methods"].items():
        c = o["cc_body"]
        md.append(f"| {n} | {mname[m]} | {o['same_sign']}/6 | {o['median_ratio']:.2f} | {c['d']:+.2f} ({fp(c['p_perm'])}) | "
                  f"{o['kept']} [{o['kept_q']}] | {o['lost']} | {o['invented']} [{o['invented_q']}] | {o['r_median']:.2f} | {o['mae']:.4f} | {o['bias']:+.4f} |")
md += ["", "## Per ROI: d (p), ratio", ""]
for n in LV:
    md += [f"### {n} directions", "", "| ROI | reference d (p, q) | DTI | INR-MSMT-CSD | LobeINR |", "|---|---|---|---|---|"]
    lv = out["by_level"][str(n)]
    for r in ROIS:
        y = lv["ref"][r]
        cells = [r, f"{y['d']:+.2f} ({fp(y['p_perm'])}, {fp(y['q_perm'])}){'*' if y['p_perm'] < .05 else ''}"]
        for m in ("dti", "inr", "lobeinr"):
            x = lv["methods"][m]["roi"][r]
            cells.append(f"{x['d']:+.2f} ({fp(x['p_perm'])}){'*' if x['p_perm'] < .05 else ''}, {lv['methods'][m]['ratio'][r]:.2f}")
        md.append("| " + " | ".join(cells) + " |")
    md.append("")
tag = ("_" + a.tag) if a.tag else ""
(L / f"ext/bpdir{tag}.json").write_text(json.dumps(out, indent=1, default=float))
(L / f"ext/tables_bpdir{tag}.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
