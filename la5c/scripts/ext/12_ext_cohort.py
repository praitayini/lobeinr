"""Extension analysis (RESULTS.md section 8): every scored LA5c subject (primary 35426 cohort + extension), both scanners.
Subjects = rows of full_cohort_subjects.tsv whose 5 per-subject JSONs exist (06 metrics, 07 claims, 07c consensus,
08 groupdiff_cov, ref_halves38 halves.json); JSONs of subjects processed on the second server were relayed (md5 checked).
  8a  paper claims, all subjects and per scanner (wins + two-sided Wilcoxon, LobeINR vs each baseline)
  8b  patient - CONTROL per JHU ROI for FA and FD, for each patient group with >= MIN_N scored subjects (SCHZ, BIPOLAR,
      ADHD; CONTROL = all controls of both scanners): y ~ group + age + sex + scanner (groupstats_ext: OLS, d = beta /
      residual SD, Freedman-Lane permutation p, 5000, BH-FDR over the 6 ROIs), unadjusted (Cohen d, label permutation),
      and per scanner (y ~ group + age + sex). Readout vs reference: sign, beta ratio, Spearman rho, kept / lost / invented.
  8c  per-subject error vs reference by group (same models)
Usage: L=... $PY scripts/ext/12_ext_cohort.py [--min-n 8]  -> ext/ext_cohort.json, ext/tables_ext.md"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cohort  # noqa: E402
import groupstats as gs  # noqa: E402
import groupstats_ext as gx  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--min-n", type=int, default=8)
a_ = ap.parse_args()
L = Path(os.environ["L"])
W = L / "full/n06_d0"
X = L / "ext"
RUN = "r2b_ss_steps"
ROIS = ("CC_genu", "CC_body", "CC_splenium", "fornix", "ALIC", "ACR")
j = lambda p: json.loads(Path(p).read_text())  # noqa: E731
paths = lambda s: (W / s / f"score/metrics_{RUN}.json", W / s / f"score/claims_{RUN}.json",  # noqa: E731
                   W / s / f"score/claims_consensus38h_{RUN}.json", W / s / f"score/groupdiff_{RUN}_cov.json",
                   L / "ref_halves38" / s / "halves.json")
info = {x["id"]: x for x in cohort.subjects()}
ids = [s for s in info if all(p.exists() for p in paths(s))]
M, C, K, G, H = ({s: j(paths(s)[i]) for s in ids} for i in range(5))
host = {s: ("server_b" if (W / s / ".RELAYED_JSON").exists() or (W / s / ".RELAYED").exists() else "server_a") for s in ids}
dxs = {s: info[s]["diagnosis"] for s in ids}
scn = {s: info[s]["scanner"] for s in ids}
mname = {"dti": "6-dir DTI", "csd": "6-dir CSD", "csd6": "6-dir CSD", "inr": "INR-MSMT-CSD", "lobeinr": "LobeINR", "ref": "reference"}
fmt_p = lambda p: f"{p:.1e}" if p < 1e-3 else f"{p:.3f}"  # noqa: E731
out = {"n": {}, "subjects": {s: {"diagnosis": dxs[s], "scanner": scn[s], "host": host[s]} for s in ids}}
for s in ids:
    k = f"{dxs[s]} {scn[s]}"
    out["n"][k] = out["n"].get(k, 0) + 1
md = [f"# Extension: all scored LA5c subjects, n = {len(ids)}", "",
      "Counts (diagnosis, scanner): " + ", ".join(f"{k} {v}" for k, v in sorted(out["n"].items())), "",
      f"LobeINR = step-matched ({RUN}). Reference = 38-dir (b0 + order[26:]); consensus = fixels / 2nd fibres reproduced by "
      "both 19-dir halves. Same protocol and scorers as section 7.", ""]


def paired(lob, oth, hb):
    lob, oth = np.asarray(lob, float), np.asarray(oth, float)
    wins = int(np.sum(lob > oth) if hb else np.sum(lob < oth))
    p = float(stats.wilcoxon(lob - oth).pvalue) if np.any(lob != oth) else 1.0
    return {"lobeinr": float(lob.mean()), "other": float(oth.mean()), "wins": wins, "n": len(lob), "p": p}


def claims_table(sub, title):
    v = lambda f: np.array([f(s) for s in sub], float)  # noqa: E731
    cl = {
        "false fixels / WM voxel, 38-dir ref": (False, {m: v(lambda s, m=m: C[s]["default"][m]["wm_false"]) for m in ("csd6", "inr", "lobeinr")}),
        "false fixels / WM voxel vs consensus": (False, {m: v(lambda s, m=m: K[s]["default"][m]["false_cons"]) for m in ("csd6", "inr", "lobeinr")}),
        "weak 2nd-fibre recall, 38-dir ref": (True, {m: v(lambda s, m=m: C[s]["default"][m]["lobe2_rec_weak"]) for m in ("csd6", "inr", "lobeinr")}),
        "weak 2nd-fibre recall, consensus": (True, {m: v(lambda s, m=m: K[s]["default"][m]["rec2w"]) for m in ("csd6", "inr", "lobeinr")}),
        "fixel F1, 38-dir ref": (True, {m: v(lambda s, m=m: C[s]["default"][m]["f1"]) for m in ("csd6", "inr", "lobeinr")}),
        "FA abs error, WM (CSD col = 6-dir DTI)": (False, {"csd6": v(lambda s: M[s]["fa_mae"]["dti6"]), "inr": v(lambda s: C[s]["inr_extras"]["fa_mae"]),
                                                          "lobeinr": v(lambda s: M[s]["fa_mae"]["lobeinr"])}),
        "|FA bias|, WM (CSD col = DTI)": (False, {"csd6": v(lambda s: abs(M[s]["fa_bias"]["dti6"])), "inr": v(lambda s: abs(C[s]["inr_extras"]["fa_bias"])),
                                                 "lobeinr": v(lambda s: abs(M[s]["fa_bias"]["lobeinr"]))}),
        "signal NRMSE, unseen dirs (CSD col = DTI)": (False, {"csd6": v(lambda s: M[s]["signal_nrmse"]["dti6"]), "inr": v(lambda s: C[s]["inr_extras"]["signal_nrmse"]),
                                                             "lobeinr": v(lambda s: M[s]["signal_nrmse"]["lobeinr"])}),
        "fODF ACC": (True, {"csd6": v(lambda s: M[s]["fodf_acc"]["csd6"]), "inr": v(lambda s: C[s]["inr_extras"]["fodf_acc"]),
                            "lobeinr": v(lambda s: M[s]["fodf_acc"]["lobeinr"])}),
    }
    res = {"n": len(sub), "claims": {}, "matched": {}}
    lines = [f"### {title} (n = {len(sub)})", "", "| measure | MSMT-CSD (6) | INR-MSMT-CSD | LobeINR | LobeINR better than CSD (p) | LobeINR better than INR (p) |",
             "|---|---|---|---|---|---|"]
    for lab, (hb, vals) in cl.items():
        a, b = paired(vals["lobeinr"], vals["csd6"], hb), paired(vals["lobeinr"], vals["inr"], hb)
        res["claims"][lab] = {"mean": {m: float(x.mean()) for m, x in vals.items()}, "vs_csd6": a, "vs_inr": b}
        lines.append(f"| {lab} | {vals['csd6'].mean():.3f} | {vals['inr'].mean():.3f} | {vals['lobeinr'].mean():.3f} | "
                     f"{a['wins']}/{a['n']} ({fmt_p(a['p'])}) | {b['wins']}/{b['n']} ({fmt_p(b['p'])}) |")
    fab = {"dti6": v(lambda s: M[s]["fa_bias"]["dti6"]), "inr": v(lambda s: C[s]["inr_extras"]["fa_bias"]), "lobeinr": v(lambda s: M[s]["fa_bias"]["lobeinr"])}
    res["fa_bias_signed"] = {k: float(x.mean()) for k, x in fab.items()}
    lines.append(f"| FA bias (signed), WM | {fab['dti6'].mean():+.3f} (> 0 in {int((fab['dti6'] > 0).sum())}) | {fab['inr'].mean():+.3f} "
                 f"(> 0 in {int((fab['inr'] > 0).sum())}) | {fab['lobeinr'].mean():+.3f} (> 0 in {int((fab['lobeinr'] > 0).sum())}) | | |")
    lines += ["", "| reference | at false rate of | baseline weak recall | LobeINR weak recall | LobeINR higher (p) | in range |", "|---|---|---|---|---|---|"]
    for refn, src, kl, ko in (("38-dir", C, "lobeinr_weak", "other_weak"), ("consensus", K, "lobeinr_rec2w", "other_rec2w")):
        for oth in ("csd6", "inr"):
            lob, ot = v(lambda s: src[s]["matched"][oth][kl]), v(lambda s: src[s]["matched"][oth][ko])
            r = paired(lob, ot, True)
            r["in_range"] = int(sum(src[s]["matched"][oth]["in_range"] for s in sub))
            res["matched"][f"{refn}.{oth}"] = r
            lines.append(f"| {refn} | {mname[oth]} | {ot.mean():.3f} | {lob.mean():.3f} | {r['wins']}/{r['n']} ({fmt_p(r['p'])}) | {r['in_range']}/{len(sub)} |")
    hv = {k: v(lambda s, k=k: (H[s]["A_vs_B"][k] + H[s]["B_vs_A"][k]) / 2) for k in ("wm_false", "lobe2_rec_weak")}
    res["halves38"] = {k: float(x.mean()) for k, x in hv.items()} | {"cons_fixels_per_vox": float(v(lambda s: K[s]["cons_fixels_per_vox"]).mean())}
    lines += ["", f"Reference half vs half: false fixels / WM voxel {hv['wm_false'].mean():.2f}, weak recall {hv['lobe2_rec_weak'].mean():.2f}; "
              f"consensus fixels / WM voxel {res['halves38']['cons_fixels_per_vox']:.2f}.", ""]
    return res, lines


out["claims"] = {}
md += ["## 8a. Paper claims", ""]
for key, sub, title in (("all", ids, "All subjects"), ("35426", [s for s in ids if scn[s] == "35426"], "Scanner 35426"),
                        ("35343", [s for s in ids if scn[s] == "35343"], "Scanner 35343")):
    if len(sub) >= 3:
        out["claims"][key], ln = claims_table(sub, title)
        md += ln


# ---------------------------------------------------------------- group differences
def contrast(pat, sub, covs_of, label):
    """pat vs CONTROL within sub. covs_of(sub) -> list of covariate arrays or None. Returns (rows, summary)."""
    g = np.array([dxs[s] == pat for s in sub], float)
    P = gs.perms(len(sub))
    covs = covs_of(sub)
    st = {}
    for meas, meths in (("fa", ("dti", "inr", "lobeinr")), ("fd", ("csd", "inr", "lobeinr"))):
        for k in ("ref", *meths):
            rows = {n: gx.group_test([G[s]["roi"][n][meas][k] for s in sub], g, covs, P) for n in ROIS}
            for n, q in zip(ROIS, gs.bh([rows[n]["p_perm"] for n in ROIS])):
                rows[n]["q_perm"] = q
                st[f"{n}.{meas}.{k}"] = rows[n]
    agg = {}
    for meas, meths in (("fa", ("dti", "inr", "lobeinr")), ("fd", ("csd", "inr", "lobeinr"))):
        for m in meths:
            a = {"same_sign": 0, "ratios": [], "rho": [], "ref_sig": 0, "kept": 0, "lost": 0, "invented": 0, "ref_sig_q": 0, "kept_q": 0, "invented_q": 0}
            for n in ROIS:
                r, x = st[f"{n}.{meas}.ref"], st[f"{n}.{meas}.{m}"]
                same = np.sign(x["beta"]) == np.sign(r["beta"])
                a["same_sign"] += int(same)
                a["ratios"].append(x["beta"] / r["beta"] if r["beta"] else float("nan"))
                a["rho"].append(float(stats.spearmanr([G[s]["roi"][n][meas][m] for s in sub], [G[s]["roi"][n][meas]["ref"] for s in sub])[0]))
                rs, ms = r["p_perm"] < 0.05, x["p_perm"] < 0.05
                a["ref_sig"] += int(rs)
                a["kept"] += int(rs and ms and same)
                a["lost"] += int(rs and not (ms and same))
                a["invented"] += int(ms and not (rs and same))
                rq, mq = r["q_perm"] < 0.05, x["q_perm"] < 0.05
                a["ref_sig_q"] += int(rq)
                a["kept_q"] += int(rq and mq and same)
                a["invented_q"] += int(mq and not (rq and same))
            a["median_ratio"], a["median_rho"] = float(np.nanmedian(a["ratios"])), float(np.median(a["rho"]))
            agg[f"{meas}.{m}"] = a
    return {"label": label, "n_pat": int(g.sum()), "n_con": int((1 - g).sum()), "stats": st, "summary": agg}


def roi_table(c, meas):
    meths = ("dti", "inr", "lobeinr") if meas == "fa" else ("csd", "inr", "lobeinr")
    ln = ["| ROI | reference d (p, q) | " + " | ".join(f"{mname[m]} d (p), ratio" for m in meths) + " |", "|---|---|" + "---|" * len(meths)]
    for n in ROIS:
        r = c["stats"][f"{n}.{meas}.ref"]
        cells = [n, f"{r['d']:+.2f} ({fmt_p(r['p_perm'])}, {fmt_p(r['q_perm'])}){'*' if r['p_perm'] < 0.05 else ''}"]
        for m in meths:
            x = c["stats"][f"{n}.{meas}.{m}"]
            cells.append(f"{x['d']:+.2f} ({fmt_p(x['p_perm'])}){'*' if x['p_perm'] < 0.05 else ''}, {x['beta'] / r['beta']:.2f}")
        ln.append("| " + " | ".join(cells) + " |")
    return ln


def summ_rows(c, tag):
    return [f"| {tag} | {k.split('.')[0].upper()} | {mname[k.split('.')[1]]} | {a['same_sign']}/6 | {a['median_ratio']:.2f} | {a['median_rho']:.2f} | "
            f"{a['ref_sig']} | {a['kept']} | {a['lost']} | {a['invented']} | {a['ref_sig_q']} / {a['kept_q']} / {a['invented_q']} |" for k, a in c["summary"].items()]


age_ = lambda sub: np.array([info[s]["age"] for s in sub], float)  # noqa: E731
sex_ = lambda sub: np.array([info[s]["sex"] == "M" for s in sub], float)  # noqa: E731
scn_ = lambda sub: np.array([scn[s] == "35343" for s in sub], float)  # noqa: E731
models = {"adj_scanner": lambda sub: [age_(sub), sex_(sub), scn_(sub)], "unadj": lambda sub: None}
out["group"] = {}
SUMH = ["| model | measure | method | same sign | median ratio | median rho | ref sig (p<.05) | kept | lost | invented | after FDR: ref sig / kept / invented |",
        "|---|---|---|---|---|---|---|---|---|---|---|"]
md += ["## 8b. Patient - CONTROL group differences per JHU ROI", "",
       "Main model: y ~ group + age + sex + scanner (OLS); d = group beta / residual SD; p = Freedman-Lane permutation p (5000); "
       "q = BH-FDR over 6 ROIs; ratio = method beta / reference beta. CONTROL = all scored controls of both scanners. "
       "Kept = reference p < 0.05 and method p < 0.05 with the same sign; invented = method p < 0.05 where the reference is not "
       "(or has the opposite sign). Sensitivity: unadjusted; each scanner alone (y ~ group + age + sex).", ""]
for pat in ("SCHZ", "BIPOLAR", "ADHD"):
    allsub = [s for s in ids if dxs[s] in (pat, "CONTROL")]
    npat = sum(dxs[s] == pat for s in allsub)
    if npat < a_.min_n:
        md += [f"### {pat} vs CONTROL: only {npat} {pat} scored, skipped (min {a_.min_n})", ""]
        continue
    res = {}
    res["adj_scanner"] = contrast(pat, allsub, models["adj_scanner"], "age + sex + scanner, both scanners")
    res["unadj"] = contrast(pat, allsub, models["unadj"], "unadjusted, both scanners")
    for sc in ("35426", "35343"):
        sub = [s for s in allsub if scn[s] == sc]
        if sum(dxs[s] == pat for s in sub) >= 4 and sum(dxs[s] == "CONTROL" for s in sub) >= 4:
            res[f"adj_{sc}"] = contrast(pat, sub, lambda q: [age_(q), sex_(q)], f"age + sex, scanner {sc} only")
    out["group"][pat] = {k: {kk: vv for kk, vv in c.items()} for k, c in res.items()}
    cv = {g_: {"n": sum(dxs[s] == g_ for s in allsub), "age": float(np.mean([info[s]["age"] for s in allsub if dxs[s] == g_])),
               "male": float(np.mean([info[s]["sex"] == "M" for s in allsub if dxs[s] == g_])),
               "on_35343": float(np.mean([scn[s] == "35343" for s in allsub if dxs[s] == g_]))} for g_ in (pat, "CONTROL")}
    out["group"][pat]["covariates"] = cv
    md += [f"### {pat} vs CONTROL (n = {cv[pat]['n']} vs {cv['CONTROL']['n']})", "",
           f"{pat}: age {cv[pat]['age']:.1f}, male {cv[pat]['male']:.2f}, on scanner 35343 {cv[pat]['on_35343']:.2f}. "
           f"CONTROL: age {cv['CONTROL']['age']:.1f}, male {cv['CONTROL']['male']:.2f}, on 35343 {cv['CONTROL']['on_35343']:.2f}.", ""]
    for meas in ("fa", "fd"):
        md += [f"{meas.upper()}, adjusted for age, sex and scanner:", ""] + roi_table(res["adj_scanner"], meas) + [""]
    md += ["Summary over the 6 ROIs:", ""] + SUMH
    for k, c in res.items():
        md += summ_rows(c, c["label"])
    md += [""]

# ---------------------------------------------------------------- per-subject error by group
md += ["## 8c. Per-subject error vs reference by group", "",
       "Mean patient / CONTROL; p = permutation p of the group term, unadjusted / adjusted for age, sex and scanner.", ""]
out["error_by_group"] = {}
for pat in ("SCHZ", "BIPOLAR", "ADHD"):
    sub = [s for s in ids if dxs[s] in (pat, "CONTROL")]
    if sum(dxs[s] == pat for s in sub) < a_.min_n:
        continue
    g = np.array([dxs[s] == pat for s in sub], float)
    P = gs.perms(len(sub))
    v = lambda f: np.array([f(s) for s in sub], float)  # noqa: E731
    errs = {}
    for key in ("fa_mae", "fa_bias"):
        for m in ("dti", "inr", "lobeinr"):
            errs[f"WM {key.replace('_', ' ')}.{m}"] = v(lambda s, key=key, m=m: G[s][key][m])
    for m in ("dti", "inr", "lobeinr"):
        errs[f"ROI FA abs error.{m}"] = v(lambda s, m=m: np.mean([abs(G[s]["roi"][n]["fa"][m] - G[s]["roi"][n]["fa"]["ref"]) for n in ROIS]))
    for m in ("csd", "inr", "lobeinr"):
        errs[f"ROI FD rel. abs error.{m}"] = v(lambda s, m=m: np.mean([abs(G[s]["roi"][n]["fd"][m] / G[s]["roi"][n]["fd"]["ref"] - 1) for n in ROIS]))
    for m in ("csd6", "inr", "lobeinr"):
        errs[f"false fixels / WM voxel.{m}"] = v(lambda s, m=m: C[s]["default"][m]["wm_false"])
        errs[f"weak recall, consensus.{m}"] = v(lambda s, m=m: K[s]["default"][m]["rec2w"])
    md += [f"### {pat} vs CONTROL", "", f"| error | method | {pat} | CONTROL | p unadj | p adj |", "|---|---|---|---|---|---|"]
    out["error_by_group"][pat] = {}
    for k, y in errs.items():
        u, ad = gx.group_test(y, g, None, P), gx.group_test(y, g, [age_(sub), sex_(sub), scn_(sub)], P)
        lab, m = k.rsplit(".", 1)
        out["error_by_group"][pat][k] = {pat: float(y[g == 1].mean()), "CONTROL": float(y[g == 0].mean()), "unadj": u, "adj": ad}
        md.append(f"| {lab} | {mname[m]} | {y[g == 1].mean():.4f} | {y[g == 0].mean():.4f} | {fmt_p(u['p_perm'])} | {fmt_p(ad['p_perm'])} |")
    md += [""]

rt = {s: W / s / f"runs/{RUN}/runtime.json" for s in ids}
ep = {s: j(p) for s, p in rt.items() if p.exists()}
if ep:
    e = [int(x["env"].split("EPOCHS=")[-1].split()[0]) for x in ep.values()]
    t = [x["train_seconds"] for x in ep.values()]
    out["training"] = {"n": len(ep), "epochs_min": min(e), "epochs_max": max(e), "train_s_median": float(np.median(t)),
                       "hosts": {h: sum(host[s] == h for s in ids) for h in ("server_a", "server_b")}}
    md += [f"Training: step-matched epochs {min(e)}-{max(e)}; median train time {np.median(t) / 60:.0f} min. Hosts: "
           + ", ".join(f"{h} {n}" for h, n in out["training"]["hosts"].items()) + "."]
(X / "ext_cohort.json").write_text(json.dumps(out, indent=1, default=float))
(X / "tables_ext.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
