"""Full-cohort analysis (scanner 35426): paper claims and SCHZ - CONTROL group differences, all subjects scored by
run_full_score.sh (full/score.status SCORED lines). LobeINR = step-matched (RUN=r2b_ss_steps). Reference = 38-dir
(b0 + order[26:]); consensus = 38-dir reference fixels / 2nd fibres reproduced by both 19-dir halves (07c).
Inputs per subject (full/n06_d0/<sub>/score): metrics_<RUN>.json (06), claims_<RUN>.json (07),
claims_consensus38h_<RUN>.json (07c), groupdiff_<RUN>_cov.json (08); $L/ref_halves38/<sub>/halves.json;
summary full/n06_d0/groupdiff_<RUN>_cov.json (08 over all subjects).
Paired tests: per-subject wins and two-sided Wilcoxon signed-rank p (LobeINR vs each baseline).
Out: full/full_cohort.json, full/tables_full.md"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cohort  # noqa: E402
import groupstats as gs  # noqa: E402

L = Path(os.environ["L"])
F = L / "full"
W = F / "n06_d0"
RUN = os.environ.get("RUN", "r2b_ss_steps")
ROIS = ("CC_genu", "CC_body", "CC_splenium", "fornix", "ALIC", "ACR")
j = lambda p: json.loads(Path(p).read_text())  # noqa: E731
info = {x["id"]: x for x in cohort.subjects("main")}
scored = [ln.split()[1] for ln in (F / "score.status").read_text().splitlines() if ln.startswith("SCORED ")]
ids = [s for s in scored if s in info]
dx = np.array([info[s]["diagnosis"] == "SCHZ" for s in ids])
age = np.array([info[s]["age"] for s in ids])
sex = np.array([info[s]["sex"] == "M" for s in ids], float)
M = {s: j(W / s / f"score/metrics_{RUN}.json") for s in ids}
C = {s: j(W / s / f"score/claims_{RUN}.json") for s in ids}
K = {s: j(W / s / f"score/claims_consensus38h_{RUN}.json") for s in ids}
G = {s: j(W / s / f"score/groupdiff_{RUN}_cov.json") for s in ids}
H = {s: j(L / "ref_halves38" / s / "halves.json") for s in ids}
GS = j(W / f"groupdiff_{RUN}_cov.json")["summary"]
P = gs.perms(len(ids))
out = {"n": {"all": len(ids), "SCHZ": int(dx.sum()), "CONTROL": int((~dx).sum())}, "subjects": ids}
md = [f"# Full cohort (scanner 35426): n = {len(ids)} ({int(dx.sum())} SCHZ, {int((~dx).sum())} CONTROL)", "",
      f"LobeINR = step-matched ({RUN}). Reference = 38-dir (b0 + order[26:]). Consensus = 38-dir reference fixels and "
      "2nd fibres reproduced by both 19-dir halves. Means over subjects; 'LobeINR better' = subjects where LobeINR "
      "beats that baseline; p = two-sided Wilcoxon signed-rank.", ""]


def paired(lob, oth, higher_better):
    lob, oth = np.asarray(lob, float), np.asarray(oth, float)
    wins = int(np.sum(lob > oth) if higher_better else np.sum(lob < oth))
    p = float(stats.wilcoxon(lob - oth).pvalue) if np.any(lob != oth) else 1.0
    return {"lobeinr": float(lob.mean()), "other": float(oth.mean()), "wins": wins, "n": len(lob), "p": p}


def fmt_p(p):
    return f"{p:.1e}" if p < 1e-3 else f"{p:.3f}"


# ---------------------------------------------------------------- claims
rows = []  # (label, {method: values}, higher_better, lobeinr values or None, others)
v = lambda f: np.array([f(s) for s in ids], float)  # noqa: E731
claims = {
    "false fixels / WM voxel, 38-dir ref (thr 0.1)": (False, {m: v(lambda s, m=m: C[s]["default"][m]["wm_false"]) for m in ("csd6", "inr", "lobeinr")}),
    "fixel F1, 38-dir ref": (True, {m: v(lambda s, m=m: C[s]["default"][m]["f1"]) for m in ("csd6", "inr", "lobeinr")}),
    "weak 2nd-fibre recall, 38-dir ref (thr 0.1)": (True, {m: v(lambda s, m=m: C[s]["default"][m]["lobe2_rec_weak"]) for m in ("csd6", "inr", "lobeinr")}),
    "2nd-fibre recall (all), 38-dir ref": (True, {m: v(lambda s, m=m: C[s]["default"][m]["lobe2_rec"]) for m in ("csd6", "inr", "lobeinr")}),
    "false fixels / WM voxel vs consensus fixels": (False, {m: v(lambda s, m=m: K[s]["default"][m]["false_cons"]) for m in ("csd6", "inr", "lobeinr")}),
    "consensus fixels recovered": (True, {m: v(lambda s, m=m: K[s]["default"][m]["rec_cons"]) for m in ("csd6", "inr", "lobeinr")}),
    "weak 2nd-fibre recall, consensus ref": (True, {m: v(lambda s, m=m: K[s]["default"][m]["rec2w"]) for m in ("csd6", "inr", "lobeinr")}),
    "2nd-fibre recall (all), consensus ref": (True, {m: v(lambda s, m=m: K[s]["default"][m]["rec2"]) for m in ("csd6", "inr", "lobeinr")}),
    "FA abs error, WM (CSD column = 6-dir DTI)": (False, {"csd6": v(lambda s: M[s]["fa_mae"]["dti6"]), "inr": v(lambda s: C[s]["inr_extras"]["fa_mae"]),
                                                         "lobeinr": v(lambda s: M[s]["fa_mae"]["lobeinr"])}),
    "|FA bias|, WM (CSD column = 6-dir DTI)": (False, {"csd6": v(lambda s: abs(M[s]["fa_bias"]["dti6"])), "inr": v(lambda s: abs(C[s]["inr_extras"]["fa_bias"])),
                                                      "lobeinr": v(lambda s: abs(M[s]["fa_bias"]["lobeinr"]))}),
    "signal NRMSE, unseen dirs (CSD column = DTI)": (False, {"csd6": v(lambda s: M[s]["signal_nrmse"]["dti6"]), "inr": v(lambda s: C[s]["inr_extras"]["signal_nrmse"]),
                                                            "lobeinr": v(lambda s: M[s]["signal_nrmse"]["lobeinr"])}),
    "fODF ACC": (True, {"csd6": v(lambda s: M[s]["fodf_acc"]["csd6"]), "inr": v(lambda s: C[s]["inr_extras"]["fodf_acc"]),
                        "lobeinr": v(lambda s: M[s]["fodf_acc"]["lobeinr"])}),
}
out["claims"] = {}
md += ["## 7a. Paper claims", "", "| measure | MSMT-CSD (6) | INR-MSMT-CSD | LobeINR | LobeINR better than CSD (p) | LobeINR better than INR (p) |",
       "|---|---|---|---|---|---|"]
for lab, (hb, vals) in claims.items():
    a, b = paired(vals["lobeinr"], vals["csd6"], hb), paired(vals["lobeinr"], vals["inr"], hb)
    out["claims"][lab] = {"mean": {m: float(x.mean()) for m, x in vals.items()}, "sd": {m: float(x.std(ddof=1)) for m, x in vals.items()},
                          "vs_csd6": a, "vs_inr": b}
    md.append(f"| {lab} | {vals['csd6'].mean():.3f} | {vals['inr'].mean():.3f} | {vals['lobeinr'].mean():.3f} | "
              f"{a['wins']}/{a['n']} ({fmt_p(a['p'])}) | {b['wins']}/{b['n']} ({fmt_p(b['p'])}) |")
fab = {"dti6": v(lambda s: M[s]["fa_bias"]["dti6"]), "inr": v(lambda s: C[s]["inr_extras"]["fa_bias"]), "lobeinr": v(lambda s: M[s]["fa_bias"]["lobeinr"])}
md.append(f"| FA bias (signed), WM | {fab['dti6'].mean():+.3f} (> 0 in {int((fab['dti6'] > 0).sum())}) | {fab['inr'].mean():+.3f} "
          f"(> 0 in {int((fab['inr'] > 0).sum())}) | {fab['lobeinr'].mean():+.3f} (> 0 in {int((fab['lobeinr'] > 0).sum())}) | | |")
out["fa_bias_signed"] = {k: float(x.mean()) for k, x in fab.items()}

md += ["", "Matched false-fixel rate: LobeINR weak 2nd-fibre recall interpolated at the baseline's false-fixel rate "
       "(thr 0.1), vs the baseline's own weak recall. 'in range' = subjects where that rate lies inside LobeINR's threshold sweep.", "",
       "| reference | at rate of | baseline weak recall | LobeINR weak recall | LobeINR higher (p) | in range |", "|---|---|---|---|---|---|"]
out["matched"] = {}
for refn, src, key_l, key_o in (("38-dir", C, "lobeinr_weak", "other_weak"), ("consensus", K, "lobeinr_rec2w", "other_rec2w")):
    for oth in ("csd6", "inr"):
        lob, ot = v(lambda s: src[s]["matched"][oth][key_l]), v(lambda s: src[s]["matched"][oth][key_o])
        inr_ = int(sum(src[s]["matched"][oth]["in_range"] for s in ids))
        r = paired(lob, ot, True)
        r["in_range"] = inr_
        out["matched"][f"{refn}.{oth}"] = r
        md.append(f"| {refn} | {'MSMT-CSD' if oth == 'csd6' else 'INR-MSMT-CSD'} | {ot.mean():.3f} | {lob.mean():.3f} | "
                  f"{r['wins']}/{r['n']} ({fmt_p(r['p'])}) | {inr_}/{len(ids)} |")

hv = {k: v(lambda s, k=k: (H[s]["A_vs_B"][k] + H[s]["B_vs_A"][k]) / 2) for k in ("wm_false", "lobe2_rec", "lobe2_rec_weak", "f1")}
cons = {k: v(lambda s, k=k: K[s][k]) for k in ("ref_fixels_per_vox", "cons_fixels_per_vox", "ref_cross", "cons_cross", "cons_weak")}
out["halves38"] = {k: float(x.mean()) for k, x in hv.items()} | {k: float(x.mean()) for k, x in cons.items()}
md += ["", f"Reference repeatability (19-dir half vs half, mean of both directions): false fixels / WM voxel {hv['wm_false'].mean():.2f}, "
       f"F1 {hv['f1'].mean():.2f}, 2nd-fibre recall {hv['lobe2_rec'].mean():.2f}, weak {hv['lobe2_rec_weak'].mean():.2f}. "
       f"Reference fixels / WM voxel {cons['ref_fixels_per_vox'].mean():.2f}, consensus {cons['cons_fixels_per_vox'].mean():.2f}; "
       f"crossings (every 3rd WM voxel) {cons['ref_cross'].mean():.0f} -> consensus {cons['cons_cross'].mean():.0f}, weak {cons['cons_weak'].mean():.0f}."]
# pilot: old 56-dir consensus vs new 38-dir-halves consensus
pil = [s for s in ids if (W / s / f"score/claims_consensus_{RUN}.json").exists()]
if pil:
    o56 = {s: j(W / s / f"score/claims_consensus_{RUN}.json") for s in pil}
    cmp_ = {}
    for nm, f56, f38 in (("weak recall LobeINR", lambda s: o56[s]["default"]["lobeinr"]["rec2w"], lambda s: K[s]["default"]["lobeinr"]["rec2w"]),
                         ("weak recall CSD", lambda s: o56[s]["default"]["csd6"]["rec2w"], lambda s: K[s]["default"]["csd6"]["rec2w"]),
                         ("weak recall INR", lambda s: o56[s]["default"]["inr"]["rec2w"], lambda s: K[s]["default"]["inr"]["rec2w"]),
                         ("LobeINR at CSD rate", lambda s: o56[s]["matched"]["csd6"]["lobeinr_rec2w"], lambda s: K[s]["matched"]["csd6"]["lobeinr_rec2w"]),
                         ("LobeINR at INR rate", lambda s: o56[s]["matched"]["inr"]["lobeinr_rec2w"], lambda s: K[s]["matched"]["inr"]["lobeinr_rec2w"]),
                         ("consensus fixels / WM voxel", lambda s: o56[s]["cons_fixels_per_vox"], lambda s: K[s]["cons_fixels_per_vox"])):
        cmp_[nm] = (float(np.mean([f56(s) for s in pil])), float(np.mean([f38(s) for s in pil])))
    wins56 = {o: sum(o56[s]["matched"][o]["lobeinr_rec2w"] > o56[s]["matched"][o]["other_rec2w"] for s in pil) for o in ("csd6", "inr")}
    wins38 = {o: sum(K[s]["matched"][o]["lobeinr_rec2w"] > K[s]["matched"][o]["other_rec2w"] for s in pil) for o in ("csd6", "inr")}
    out["pilot_consensus_56_vs_38h"] = {"n": len(pil), "means": cmp_, "wins56": wins56, "wins38h": wins38}
    md += ["", f"Pilot subjects (n = {len(pil)}), old 56-dir consensus -> new 38-dir-halves consensus: " +
           "; ".join(f"{k} {a:.3f} -> {b:.3f}" for k, (a, b) in cmp_.items()) +
           f". LobeINR higher at matched rate: vs CSD {wins56['csd6']}/{len(pil)} -> {wins38['csd6']}/{len(pil)}, vs INR {wins56['inr']}/{len(pil)} -> {wins38['inr']}/{len(pil)}."]

# ---------------------------------------------------------------- group differences
st = GS["stats"]
md += ["", "## 7b. SCHZ - CONTROL group difference per JHU ROI", "",
       f"Model per ROI: value ~ group + age + sex (OLS). d = covariate-adjusted d (group beta / residual SD). "
       f"p = Freedman-Lane permutation p (5000). Ratio = method beta / reference beta. Covariates: age SCHZ "
       f"{st['covariates']['age_mean']['SCHZ']:.1f} / CONTROL {st['covariates']['age_mean']['CONTROL']:.1f}, male "
       f"{st['covariates']['male_frac']['SCHZ']:.2f} / {st['covariates']['male_frac']['CONTROL']:.2f}. * = p < 0.05; q = BH-FDR over 6 ROIs.", ""]
out["group"] = {}
meth = {"fa": ("dti", "inr", "lobeinr"), "fd": ("csd", "inr", "lobeinr")}
mname = {"dti": "6-dir DTI", "csd": "6-dir CSD", "inr": "INR-MSMT-CSD", "lobeinr": "LobeINR", "ref": "reference"}
roi_vals = lambda meas, n, k: np.array([G[s]["roi"][n][meas][k] for s in ids])  # noqa: E731
for mdl in ("adj", "unadj"):
    agg = {}
    for meas in ("fa", "fd"):
        md += ["", f"### {meas.upper()}, {'adjusted for age and sex' if mdl == 'adj' else 'unadjusted (Cohen d, label permutation p)'}", "",
               "| ROI | reference d (p) | " + " | ".join(f"{mname[m]} d (p), ratio, rho" for m in meth[meas]) + " |",
               "|---|---|" + "---|" * len(meth[meas])]
        for n in ROIS:
            r = st["roi"][f"{n}.{meas}.ref.{mdl}"]
            cells = [n, f"{r['d']:+.2f} ({fmt_p(r['p_perm'])}){'*' if r['p_perm'] < 0.05 else ''}"]
            for m in meth[meas]:
                x = st["roi"].get(f"{n}.{meas}.{m}.{mdl}")
                if x is None:
                    cells.append("-")
                    continue
                rho = float(stats.spearmanr(roi_vals(meas, n, m), roi_vals(meas, n, "ref"))[0])
                ratio = x["beta"] / r["beta"] if r["beta"] != 0 else float("nan")
                same = np.sign(x["beta"]) == np.sign(r["beta"])
                a = agg.setdefault(f"{meas}.{m}", {"same_sign": 0, "ratios": [], "rho": [], "sig_kept": 0, "sig_lost": 0, "sig_invented": 0,
                                                   "ref_sig": 0, "n_roi": 0, "sig_q_kept": 0, "sig_q_invented": 0})
                a["n_roi"] += 1
                a["same_sign"] += int(same)
                a["ratios"].append(ratio)
                a["rho"].append(rho)
                rs, ms = r["p_perm"] < 0.05, x["p_perm"] < 0.05
                a["ref_sig"] += int(rs)
                a["sig_kept"] += int(rs and ms and same)
                a["sig_lost"] += int(rs and not (ms and same))
                a["sig_invented"] += int((not rs) and ms)
                a["sig_q_kept"] += int(r["q_perm"] < 0.05 and x["q_perm"] < 0.05 and same)
                a["sig_q_invented"] += int(r["q_perm"] >= 0.05 and x["q_perm"] < 0.05)
                cells.append(f"{x['d']:+.2f} ({fmt_p(x['p_perm'])}){'*' if x['p_perm'] < 0.05 else ''}, {ratio:.2f}, {rho:.2f}")
            md.append("| " + " | ".join(cells) + " |")
    md += ["", f"Summary ({'adjusted' if mdl == 'adj' else 'unadjusted'}), over the 6 ROIs:", "",
           "| measure | method | same sign as reference | median ratio | median rho vs reference | reference significant | kept | lost | invented | kept / invented after FDR |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for k, a in agg.items():
        a["median_ratio"] = float(np.median(a["ratios"]))
        a["median_rho"] = float(np.median(a["rho"]))
        meas, m = k.split(".")
        md.append(f"| {meas.upper()} | {mname[m]} | {a['same_sign']}/{a['n_roi']} | {a['median_ratio']:.2f} | {a['median_rho']:.2f} | "
                  f"{a['ref_sig']} | {a['sig_kept']} | {a['sig_lost']} | {a['sig_invented']} | {a['sig_q_kept']} / {a['sig_q_invented']} |")
    out["group"][mdl] = agg

# ---------------------------------------------------------------- per-subject error by group
md += ["", "## 7c. Per-subject error vs reference, SCHZ vs CONTROL", "",
       "Mean SCHZ / CONTROL; p = permutation p of the group term, unadjusted / adjusted for age and sex.", "",
       "| error | method | SCHZ | CONTROL | p unadj | p adj |", "|---|---|---|---|---|---|"]
errs = {}
for key in ("fa_mae", "fa_bias"):
    for m in ("dti", "inr", "lobeinr"):
        errs[f"WM {key.replace('_', ' ')}.{m}"] = v(lambda s, key=key, m=m: G[s][key][m])
for m in ("csd", "inr", "lobeinr"):
    errs[f"ROI FD rel. abs error.{m}"] = v(lambda s, m=m: np.mean([abs(G[s]["roi"][n]["fd"][m] / G[s]["roi"][n]["fd"]["ref"] - 1) for n in ROIS]))
for m in ("dti", "inr", "lobeinr"):
    errs[f"ROI FA abs error.{m}"] = v(lambda s, m=m: np.mean([abs(G[s]["roi"][n]["fa"][m] - G[s]["roi"][n]["fa"]["ref"]) for n in ROIS]))
for m in ("csd6", "inr", "lobeinr"):
    errs[f"false fixels / WM voxel.{m}"] = v(lambda s, m=m: C[s]["default"][m]["wm_false"])
    errs[f"weak recall, consensus.{m}"] = v(lambda s, m=m: K[s]["default"][m]["rec2w"])
out["error_by_group"] = {}
for k, y in errs.items():
    u, a = gs.group_test(y, dx.astype(float), P=P), gs.group_test(y, dx.astype(float), age, sex, P=P)
    lab, m = k.rsplit(".", 1)
    out["error_by_group"][k] = {"SCHZ": float(y[dx].mean()), "CONTROL": float(y[~dx].mean()), "unadj": u, "adj": a}
    md.append(f"| {lab} | {mname.get(m, {'csd6': '6-dir CSD'}.get(m, m))} | {y[dx].mean():.4f} | {y[~dx].mean():.4f} | {fmt_p(u['p_perm'])} | {fmt_p(a['p_perm'])} |")

ep = {s: j(W / s / f"runs/{RUN}/runtime.json") for s in ids if (W / s / f"runs/{RUN}/runtime.json").exists()}
if ep:
    e = [int(x["env"].split("EPOCHS=")[-1].split()[0]) for x in ep.values()]
    t = [x["train_seconds"] for x in ep.values()]
    out["training"] = {"epochs_min": min(e), "epochs_max": max(e), "train_s_median": float(np.median(t))}
    md += ["", f"Training: step-matched epochs {min(e)}-{max(e)}; median train time {np.median(t) / 60:.0f} min."]
(F / "full_cohort.json").write_text(json.dumps(out, indent=1, default=float))
(F / "tables_full.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
