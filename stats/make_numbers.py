"""Regenerate results/numbers.tex (\\newcommand macros for every number the paper needs) and results/numbers_map.md
(macro <-> [XXX] location in the paper source) from whatever results exist now.

Values: mean $\\pm$ SD over the held-out subjects available so far (seed 0; "mean" alone when n = 1, "--" when none).
p-values (paired two-sided exact Wilcoxon) are printed only once n >= MIN_TEST_N; below that the macro is the pending
marker "n<6" (a fixed string that main.tex \\npendSmallN matches; it does not state the threshold).
Statistics (sections/experiments.tex, Statistics paragraph): primary endpoints E1-E3 (A2 = LobeINR, frontier areas, a2_macros),
exact paired two-sided Wilcoxon, Holm over the three. Every other comparison is secondary: same test, Benjamini-Hochberg
FDR within its family (each evaluation level; the 2x2 ablation; ss1000 per reference; per-bundle Dice; SHOREPred per
setting); secondary p macros hold the BH q. Table cells get a superscript * when q < 0.05 and n >= MIN_TEST_N (A2 block:
E1-E3 cells use the primary Holm p). The old R2b-centred "P1/P2" comparisons (\nPrimary..., R2b vs INR-MSMT-CSD: WM false
fixels / voxel; weak recall at INR's false/vox) are no longer primary: they are secondary tests in the R2b fixel family.
PHASE 2 (re-preprocessed HCP): inputs under MIDL_MP (default results/hcp: results/, results_refb/, runs/nodf runtime,
subjects.json). Tractography: final protocol (final_act2m: iFOD2 + ACT + GMWMI, 2M, 40-250 mm,
one tractogram; FBC one draw), read from results/<S>/sp6/<run>/tracto_final.json (mean.all_dice / focus_dice, fbc.mean,
tractseg.dice_mean, tdi_dice_per_bundle). The old protocol-v2 tracto.json / fbc.json files are never read.
Macro names: \\n<Group><Method><Metric>, letters only (LaTeX), e.g. \\nMainOursACCzero, \\nFullINRNRMSEbThree,
\\nSingleNeSHFone, \\nPrimaryFalseP. Methods: MSMT, INR, NoLobe (TW40), Ours (R2b), NeSH, NODF; single shell: NeSH, NODF, INR, Ours.
LA5c clinical cohort (\\nLA...): read from the la5c_nodenoise JSONs that RESULTS.md sections 8-10 and the ext/ tables are
built from (la5c_macros); its tests lie outside the HCP families. Its p/q/d macros are math-mode values (use inside $...$;
equalities work with \\pv/\\qv, a value starting with "<" is a bound: write $p\\nLAFalseP$).
Usage: make_numbers.py [--out DIR]   (default DIR = $NUMBERS_OUT)
"""
from __future__ import annotations

import argparse
import hashlib
import os
import json
import math
import re
import subprocess
import time
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

MP = Path(os.environ["MIDL_MP"])   # phase-2 input view (results/hcp)
OUT_DEFAULT = Path(os.environ["NUMBERS_OUT"])   # never MP/results (= the real results/)
TRACTO_PENDING = False  # phase 2: final tracking protocol complete (10/10); tracto_final.json only
WIL_NONEXACT = []      # tests that fell back from the exact null (zero or tied |d|)
DUMP = {}              # per-subject values behind the macros (out/per_subject.json, for claim checks; no p-values)
PAPER = Path("sections")      # paper source dir, documentation only
SJ = json.loads((MP / "subjects.json").read_text())
HO = SJ.get("order", SJ["heldout"])
MAIN_M = [("MSMT", "msmt_csd"), ("INR", "inr_msmtcsd"), ("NoLobe", "tw40"), ("Ours", "r2b"), ("NeSH", "nesh"), ("NODF", "nodf")]
SP_TRAIN = {"hcp_sub111312", "hcp_sub125525"}        # in SHOREPred's training split (whole_subject_list.json)
# NODF cells use the held-out subjects with a faithful_v1 NODF fit in that setting (NODF_SUBJ(T), set after nodf_ok);
# Ours-vs-NODF tests join the secondary (BH) families like every other baseline once n >= MIN_TEST_N.
MIN_TEST_N = 7   # paired tests (and their families) only with >= 7 paired subjects; p printed only then
SINGLE_M = [("NeSH", "nesh"), ("NODF", "nodf"), ("INR", "inr_msmtcsd_ss"), ("Ours", "r2b_ss")]
FOCUS = ["CST_left", "CST_right", "CC", "SLF_I_left", "SLF_II_left", "SLF_III_left", "AF_left", "SLF_I_right",
         "SLF_II_right", "SLF_III_right", "AF_right"]


INCLUDE_PHANTOM = False
NODF_PROTOCOL = "faithful_v1"   # methods/nodf/PROTOCOL.md; NODF scores count only for runs fitted with this protocol


def nodf_ok(S, T):
    rt = MP / "runs" / S / T / "nodf" / "runtime.json"
    try:
        return json.loads(rt.read_text()).get("protocol") == NODF_PROTOCOL
    except (OSError, ValueError):
        return False


def NODF_SUBJ(T):
    return [S for S in HO if nodf_ok(S, T)]


def load(S, T, run, kind="metrics", root="results"):
    if run == "nodf" and not nodf_ok(S, T):
        return None   # missing or pre-faithful NODF fit: pending ("--") in the paper
    if TRACTO_PENDING and kind == "tracto":
        return None   # tractography pending (old protocol-v2 500k tracto.json files must not be read)
    p = MP / root / S / T / run / ("tracto_final.json" if kind == "tracto" else f"{kind}.json")
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    if kind == "metrics" and isinstance(d.get("summary"), dict):
        for b in (1000, 2000, 3000):   # heldout_lsn score_ho.py (A2, A2-LL) writes NRMSE only under nrmse.per_shell
            v = g(d, "nrmse", "per_shell", str(b), "nrmse_brain")
            if d["summary"].get(f"nrmse_b{b}") is None and v is not None:
                d["summary"][f"nrmse_b{b}"] = v
        sf = p.with_name("signal_full.json")   # A2 / A2-LL SSIM, DTI and tissue-fraction scores (midl_paper score.py)
        if sf.exists():
            for k, v in json.loads(sf.read_text())["summary"].items():
                if d["summary"].get(k) is None and v is not None:
                    d["summary"][k] = v
    return d


def g(d, *ks):
    for k in ks:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def ssim_mean(m):
    v = [g(m, "summary", f"ssim_b{b}") for b in (1000, 2000, 3000)]
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None


def fbc(S, run):
    if TRACTO_PENDING:
        return None
    if run == "nodf" and not nodf_ok(S, "sp6"):
        return None
    p = MP / "results" / S / "sp6" / run / "tracto_final.json"   # final protocol: one FBC draw (n 20000, thr 0.125)
    if p.exists():
        v = g(json.loads(p.read_text()), "fbc", "mean")
        return None if v is None else 100 * v   # % of streamlines spurious
    return None


def f2f01(m, key):
    """Value of the fod2fixel refit sweep at threshold 0.1 (the readout of false fixels and of the primary endpoints)."""
    sw = g(m, "sweep", "refit_f2f")
    if not sw or 0.1 not in list(sw["fmls_peak_value"]):
        return None
    return sw[key][list(sw["fmls_peak_value"]).index(0.1)]


# metric key -> (getter(metrics, tracto, S, run), format, lower_is_better)
MET = {
    "NRMSEbOne": (lambda m, t, S, r: g(m, "summary", "nrmse_b1000"), "{:.3f}", True),
    "NRMSEbTwo": (lambda m, t, S, r: g(m, "summary", "nrmse_b2000"), "{:.3f}", True),
    "NRMSEbThree": (lambda m, t, S, r: g(m, "summary", "nrmse_b3000"), "{:.3f}", True),
    "SSIM": (lambda m, t, S, r: ssim_mean(m), "{:.3f}", False),
    "FAerr": (lambda m, t, S, r: g(m, "summary", "fa_mae_wm"), "{:.3f}", True),
    "MDerr": (lambda m, t, S, r: None if g(m, "summary", "md_mae_wm") is None else 1e3 * g(m, "summary", "md_mae_wm"), "{:.4f}", True),
    "GMfrac": (lambda m, t, S, r: g(m, "summary", "gm_frac_mae_brain"), "{:.3f}", True),
    "CSFfrac": (lambda m, t, S, r: g(m, "summary", "csf_frac_mae_brain"), "{:.3f}", True),
    "ACCzero": (lambda m, t, S, r: g(m, "summary", "acc_l0"), "{:.3f}", False),
    "ACCtwo": (lambda m, t, S, r: g(m, "summary", "acc"), "{:.3f}", False),
    "Fone": (lambda m, t, S, r: g(m, "summary", "f1"), "{:.3f}", False),
    "False": (lambda m, t, S, r: g(m, "summary", "wm_false"), "{:.3f}", True),
    "RecAll": (lambda m, t, S, r: f2f01(m, "lobe2_rec"), "{:.3f}", False),       # fod2fixel refit, threshold 0.1
    "RecWeak": (lambda m, t, S, r: f2f01(m, "lobe2_rec_weak"), "{:.3f}", False),   # fod2fixel refit, threshold 0.1
    "AngErr": (lambda m, t, S, r: g(m, "summary", "ang_err"), "{:.2f}", True),
    "AFDerr": (lambda m, t, S, r: g(m, "summary", "afd_mae_rel"), "{:.3f}", True),
    "DiceAll": (lambda m, t, S, r: g(t, "mean", "all_dice"), "{:.3f}", False),
    "DiceFocus": (lambda m, t, S, r: g(t, "mean", "focus_dice"), "{:.3f}", False),
    "FBC": (lambda m, t, S, r: fbc(S, r), "{:.1f}", True),
}
MAIN_ROWS = ["NRMSEbThree", "SSIM", "FAerr", "MDerr", "ACCzero", "Fone", "False", "RecAll", "RecWeak", "AngErr", "DiceAll", "FBC"]
FULL_ROWS = ["NRMSEbOne", "NRMSEbTwo", "NRMSEbThree", "SSIM", "FAerr", "MDerr", "GMfrac", "CSFfrac", "ACCzero", "ACCtwo",
             "Fone", "False", "RecAll", "RecWeak", "AngErr", "AFDerr", "DiceAll", "DiceFocus", "FBC"]
LEVEL = {"NRMSEbOne": "signal", "NRMSEbTwo": "signal", "NRMSEbThree": "signal", "SSIM": "signal", "FAerr": "scalar",
         "MDerr": "scalar", "GMfrac": "scalar", "CSFfrac": "scalar", "ACCzero": "fodf", "ACCtwo": "fodf", "Fone": "fixel",
         "False": "fixel", "RecAll": "fixel", "RecWeak": "fixel", "AngErr": "fixel", "AFDerr": "fixel", "DiceAll": "tract",
         "DiceFocus": "tract", "FBC": "tract"}
assert set(LEVEL) == set(MET)
SINGLE_ROWS = ["ACCzero", "Fone", "False", "RecWeak", "NRMSEbThree"]
# single-shell b=1000 (ss1000, the paper's single-shell setting). Macro names fixed by the paper
# (results/MACROS_ss1000_PAPER_USES.md): nOne<Lab><Key> vs the 3-shell reference, nOneRefOne<Lab><Key> vs ref_b1000.
ONE_M = [("MSMT", "msmt_csd"), ("INR", "inr_msmtcsd_ss"), ("NoLobe", "tw40_ss"), ("Ours", "r2b_ss"), ("NeSH", "nesh"), ("NODF", "nodf"),
         ("Learned", "a2")]   # Learned = A2 on ss1000 (appendix tab:single1000 row "LobeINR (learned)"): cells only, not tested
ONE_ROWS = ["ACCzero", "Fone", "False", "RecWeak", "AngErr", "NRMSEbOne", "RecAll", "FAerr", "MDerr"]
ONE_REF_ROWS = ["ACCzero", "Fone", "False", "RecWeak", "AngErr", "RecAll"]
# ss1000 frontier area of all weak crossings (fod2fixel refit sweep), bands pre-specified in phase2/code/analyze_p2.py
# (BAND["ss1000"]): 3-shell reference 0.60-1.10, b=1000 reference 0.55-0.95 false fixels / WM voxel. Ours (r2b_ss) vs INR and
# two-tissue CSD; the tests join the ss1000 family of their reference (BH).
ONE_BAND = {"results": (0.60, 1.10), "results_refb": (0.55, 0.95)}
ONE_AREA_M = [("Ours", "r2b_ss"), ("INR", "inr_msmtcsd_ss"), ("MSMT", "msmt_csd")]


def holm(ps):
    idx = [i for i, p in enumerate(ps) if p is not None and not math.isnan(p)]
    out = [None] * len(ps)
    run = 0.0
    for r, i in enumerate(sorted(idx, key=lambda i: ps[i])):
        run = max(run, min(1.0, (len(idx) - r) * ps[i]))
        out[i] = run
    return out


def bh(ps):
    """Benjamini-Hochberg adjusted q-values (step-up, capped at 1); None/NaN entries stay None and are not counted."""
    idx = [i for i, p in enumerate(ps) if p is not None and not math.isnan(p)]
    out = [None] * len(ps)
    m, run = len(idx), 1.0
    for r, i in reversed(list(enumerate(sorted(idx, key=lambda i: ps[i]), start=1))):
        run = min(run, m * ps[i] / r)
        out[i] = min(1.0, run)
    return out


def wil(x, y):
    d = np.array(x) - np.array(y)
    if len(d) < 2 or not np.any(d != 0):
        return None
    a = np.abs(d[d != 0])
    # exact null needs no zero differences and no tied |d|; otherwise fall back to scipy's default (normal approx.)
    method = "exact" if len(a) == len(d) and len(np.unique(a)) == len(a) else "auto"
    if method != "exact":
        WIL_NONEXACT.append((len(d), int((d == 0).sum()), len(a) - len(np.unique(a))))
    try:
        return float(wilcoxon(x, y, method=method).pvalue)
    except ValueError:
        return None


def fmt_ms(v, f):
    v = [x for x in v if x is not None]
    if not v:
        return "--"
    if len(v) == 1:
        return f.format(v[0])
    return f"{f.format(np.mean(v))} $\\pm$ {f.replace('+', '').format(np.std(v, ddof=1))}"   # SD is unsigned even when the mean is signed


def fmt_p(p, n):
    if n < MIN_TEST_N:   # untested: pending marker, matched by \npendSmallN in main.tex (fixed string, not the threshold)
        return "n<6"
    if p is None:
        return "--"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


LA5C = Path(os.environ["MIDL_LA5C"])
LA5C_TAG = "midl2027-paper-v2"
LA5C_COHORT = "ext/ext_cohort_all.json"      # RESULTS.md section 8 (8a final, 8b, 8d, 8e); ext/tables_ext_all.md
LA5C_BPDIR = "ext/bpdir_n128_24.json"        # RESULTS.md section 10 (6/12/24 directions); ext/tables_bpdir_n128{,_24}.md
LA5C_ROIS = ["CC_genu", "CC_body", "CC_splenium", "fornix", "ALIC", "ACR"]


def fmt_p_sci(p):
    """Math-mode p/q as the LA5c text prints it: 2 decimals >= 0.1, 3 below, a\\times10^{-k} below 0.001,
    and the bound <10^{-k} (k a multiple of 10) below 1e-10."""
    if p is None:
        return "--"
    if p < 1e-10:
        return f"<10^{{-{10 * int(-math.log10(p) // 10)}}}"
    if p < 0.001:
        e = math.floor(math.log10(p))
        m = round(p / 10 ** e)
        if m == 10:
            m, e = 1, e + 1
        return f"{m}\\times10^{{{e}}}"
    return f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


def la5c_macros(put):
    """\\nLA... macros for the LA5c paragraphs (appendix app:la5c, results LA5c paragraph, Fig la5c caption).

    Returns (math-mode macro names, comment lines naming the sources)."""
    math_names = set()

    def putm(name, val, where):
        math_names.add(name)
        put(name, val, where)

    srcs = [LA5C / LA5C_COHORT, LA5C / LA5C_BPDIR]
    if not all(p.exists() for p in srcs):
        put("nLAN", "--", "LA5c sources missing: " + ", ".join(str(p) for p in srcs if not p.exists()))
        return math_names, ["% LA5c: sources missing, macros pending"]
    try:
        rev = os.environ.get("MIDL_LA5C_REV") or subprocess.run(["git", "-C", str(LA5C), "describe", "--tags", "--always", "--dirty"],
                                                                capture_output=True, text=True, timeout=10).stdout.strip() or "?"
    except (OSError, subprocess.SubprocessError):
        rev = "?"
    cmt = [f"% LA5c macros (\\nLA...): {LA5C.relative_to(LA5C.parents[1])} (git {rev}; paper tag {LA5C_TAG}); RESULTS.md sections 8-10"]
    cmt += [f"%   {p.relative_to(LA5C)} md5 {hashlib.md5(p.read_bytes()).hexdigest()}" for p in srcs]
    cmt += ["%   p/q/d macros are math-mode values (use inside $...$); a value starting with '<' is a bound"]
    co, bd = json.loads(srcs[0].read_text()), json.loads(srcs[1].read_text())
    cl = co["claims"]["all"]
    n = cl["n"]
    ff = cl["claims"]["false fixels / WM voxel, 38-dir ref"]
    put("nLAN", str(n), "LA5c subjects (results.tex Fig la5c caption '192 subjects'; appendix app:la5c)")
    put("nLARegions", str(len(LA5C_ROIS)), "LA5c JHU regions in the group analysis ('six regions', 'of six')")
    put("nLAFalseFewerCSDCount", str(ff["vs_csd6"]["wins"]), "LA5c: subjects with fewer false fixels/WM voxel than CSD (Fig la5c caption, appendix l.356 '191')")
    put("nLAFalseFewerINRCount", str(ff["vs_inr"]["wins"]), "LA5c: subjects with fewer false fixels/WM voxel than INR-MSMT-CSD ('192')")
    putm("nLAFalseP", fmt_p_sci(max(ff["vs_csd6"]["p"], ff["vs_inr"]["p"])),
         f"LA5c false fixels, LobeINR vs CSD (p={ff['vs_csd6']['p']:.2g}) and vs INR (p={ff['vs_inr']['p']:.2g}), Wilcoxon; "
         "larger of the two; replaces 'p<10^{-30}' at results.tex l.81 and appendix.tex l.356 (bound: $p\\nLAFalseP$)")
    for sc, lab in (("35426", "A"), ("35343", "B")):
        c = co["claims"][sc]
        f = c["claims"]["false fixels / WM voxel, 38-dir ref"]
        put(f"nLAScan{lab}N", str(c["n"]), f"LA5c scanner {sc}: subjects")
        put(f"nLAScan{lab}FalseFewerCSDCount", str(f["vs_csd6"]["wins"]), f"LA5c scanner {sc}: fewer false fixels than CSD (appendix.tex l.356)")
        put(f"nLAScan{lab}FalseFewerINRCount", str(f["vs_inr"]["wins"]), f"LA5c scanner {sc}: fewer false fixels than INR-MSMT-CSD")
    mc = cl["matched"]["consensus.csd6"]
    put("nLAWeakMatchedOurs", f"{mc['lobeinr']:.3f}", "LA5c weak recall at CSD's false-fixel rate, consensus ref, LobeINR (appendix.tex l.357 '0.111')")
    put("nLAWeakMatchedCSD", f"{mc['other']:.3f}", "LA5c weak recall of CSD, consensus ref (appendix.tex l.357 '0.116')")
    putm("nLAWeakMatchedP", fmt_p_sci(mc["p"]), f"LA5c matched weak recall LobeINR vs CSD, Wilcoxon (p={mc['p']:.2g}); appendix.tex l.357 '3\\times10^{{-7}}'")
    mi = cl["matched"]["consensus.inr"]
    put("nLAINRRateOutOfRangeCount", str(mi["n"] - mi["in_range"]), "LA5c: subjects where INR's false-fixel rate is outside LobeINR's sweep (appendix.tex l.358 '144')")

    def st(dx, roi, meth):
        return co["group"][dx]["adj_scanner"]["stats"][f"{roi}.fa.{meth}"]

    def ss(dx, meth):
        return co["group"][dx]["adj_scanner"]["summary"][f"fa.{meth}"]

    meths = (("DTI", "dti"), ("INR", "inr"), ("Ours", "lobeinr"))
    # schizophrenia (RESULTS 8b): adjusted for age, sex, scanner; Freedman-Lane permutation p, BH over the 6 ROIs
    g = co["group"]["SCHZ"]["adj_scanner"]
    put("nLASchzN", str(g["n_pat"]), "LA5c schizophrenia subjects (29)")
    put("nLAConN", str(g["n_con"]), "LA5c controls (88)")
    put("nLASchzRefSigCount", str(ss("SCHZ", "lobeinr")["ref_sig"]), "LA5c SCHZ: reference effects at permutation p<0.05 (appendix.tex l.362 'two effects')")
    for lab, m in meths:
        put(f"nLASchzSameSign{lab}", str(ss("SCHZ", m)["same_sign"]), f"LA5c SCHZ: regions where {lab} keeps the reference sign (results.tex l.75 'six of six' / 'DTI: five')")
    for roi, R in (("ACR", "ACR"), ("ALIC", "ALIC")):
        r = st("SCHZ", roi, "ref")
        putm(f"nLASchz{R}RefD", f"{r['d']:.2f}", f"LA5c SCHZ {roi} reference d")
        putm(f"nLASchz{R}RefP", fmt_p_sci(r["p_perm"]), f"LA5c SCHZ {roi} reference permutation p")
        putm(f"nLASchz{R}RefQ", fmt_p_sci(r["q_perm"]), f"LA5c SCHZ {roi} reference BH q over 6 ROIs" + (" (appendix.tex l.362 'q=0.010')" if roi == "ACR" else ""))
        for lab, m in meths:
            s = st("SCHZ", roi, m)
            putm(f"nLASchz{R}{lab}D", f"{s['d']:.2f}", f"LA5c SCHZ {roi} d, {lab}")
            putm(f"nLASchz{R}{lab}P", fmt_p_sci(s["p_perm"]), f"LA5c SCHZ {roi} permutation p, {lab}")
            putm(f"nLASchz{R}{lab}Q", fmt_p_sci(s["q_perm"]), f"LA5c SCHZ {roi} BH q, {lab}")
    acr = [st("SCHZ", "ACR", m) for _, m in meths]
    put("nLASchzACRKeptCount", str(sum(s["p_perm"] < 0.05 for s in acr)), "LA5c SCHZ: methods (of 3) with ACR at p<0.05 (results.tex l.75, appendix.tex l.362 'every method kept ACR at p<0.05')")
    put("nLASchzACRKeptFDRCount", str(sum(s["q_perm"] < 0.05 for s in acr)), "LA5c SCHZ: methods with ACR at q<0.05 ('but not after FDR' = 0)")
    putm("nLASchzACRMaxP", fmt_p_sci(max(s["p_perm"] for s in acr)), "LA5c SCHZ: largest ACR permutation p over the 3 methods")
    putm("nLASchzACRMinQ", fmt_p_sci(min(s["q_perm"] for s in acr)), "LA5c SCHZ: smallest ACR BH q over the 3 methods")
    # bipolar (RESULTS 8d)
    g = co["group"]["BIPOLAR"]["adj_scanner"]
    put("nLABpN", str(g["n_pat"]), "LA5c bipolar subjects (40)")
    put("nLABpRefSigCount", str(ss("BIPOLAR", "lobeinr")["ref_sig"]), "LA5c BP: reference effects at p<0.05 ('the single nominal bipolar effect')")
    r = st("BIPOLAR", "CC_body", "ref")
    putm("nLABpCCBodyRefD", f"{r['d']:.2f}", "LA5c BP CC body reference d (appendix.tex l.363 '-0.48')")
    putm("nLABpCCBodyRefP", fmt_p_sci(r["p_perm"]), "LA5c BP CC body reference permutation p (appendix.tex l.363 'p=0.020')")
    putm("nLABpCCBodyRefQ", fmt_p_sci(r["q_perm"]), "LA5c BP CC body reference BH q (appendix.tex l.363 'q=0.12')")
    put("nLABpCCBodyLostCount", str(sum(st("BIPOLAR", "CC_body", m)["p_perm"] >= 0.05 for _, m in meths)), "LA5c BP: methods (of 3) that lose CC body ('which every method lost' = 3)")
    rat = [st("BIPOLAR", "CC_body", m)["beta"] / r["beta"] for _, m in meths]
    put("nLABpCCBodyRatioMin", f"{min(rat):.2f}", "LA5c BP CC body effect ratio method/reference, smallest over methods (appendix.tex l.363 '0.41')")
    put("nLABpCCBodyRatioMax", f"{max(rat):.2f}", "LA5c BP CC body effect ratio, largest ('0.51')")
    med = [ss("BIPOLAR", m)["median_ratio"] for _, m in meths]
    put("nLABpMedianRatioMin", f"{min(med):.2f}", "LA5c BP median effect ratio over 6 regions, smallest over methods ('0.20')")
    put("nLABpMedianRatioMax", f"{max(med):.2f}", "LA5c BP median effect ratio, largest ('0.52')")
    # bipolar re-run at 6 / 12 / 24 input directions (RESULTS 10; same 128 subjects at every level)
    put("nLABpDirN", str(bd["n_candidates"]), "LA5c BP direction re-run: subjects (appendix.tex l.364 '128')")
    put("nLABpDirBpN", str(bd["n_bipolar"]), "LA5c BP direction re-run: bipolar subjects (40)")
    put("nLABpDirConN", str(bd["n_control"]), "LA5c BP direction re-run: controls (88)")
    for lev, W in (("12", "Twelve"), ("24", "TwentyFour")):
        L = bd["by_level"][lev]
        ds = [L["methods"][m]["cc_body"]["d"] for _, m in meths]
        lo, hi = sorted(ds, key=abs)[0], sorted(ds, key=abs)[-1]
        putm(f"nLABp{W}CCBodyRefD", f"{L['ref']['CC_body']['d']:.2f}", f"LA5c BP {lev} dirs: reference CC body d in this run")
        putm(f"nLABp{W}CCBodyDFrom", f"{lo:.2f}", f"LA5c BP {lev} dirs: CC body d, smallest |d| over methods ('d=-0.50' / '-0.52')")
        putm(f"nLABp{W}CCBodyDTo", f"{hi:.2f}", f"LA5c BP {lev} dirs: CC body d, largest |d| over methods ('-0.55' / '-0.56')")
        put(f"nLABp{W}CCBodyKeptCount", str(sum(L["methods"][m]["cc_body"]["p_perm"] < 0.05 for _, m in meths)),
            f"LA5c BP {lev} dirs: methods (of 3) with CC body at p<0.05 ('recovered ... for every method' = 3)")
        putm(f"nLABp{W}CCBodyMaxP", fmt_p_sci(max(L["methods"][m]["cc_body"]["p_perm"] for _, m in meths)), f"LA5c BP {lev} dirs: largest CC body p over methods")
        for lab, m in meths:
            put(f"nLABp{W}SameSign{lab}", str(L["methods"][m]["same_sign"]), f"LA5c BP {lev} dirs: regions with the reference sign, {lab}")
            put(f"nLABp{W}MedianRatio{lab}", f"{L['methods'][m]['median_ratio']:.2f}", f"LA5c BP {lev} dirs: median effect ratio, {lab}")
    # ADHD (RESULTS 8e)
    g = co["group"]["ADHD"]["adj_scanner"]
    put("nLAAdhdN", str(g["n_pat"]), "LA5c ADHD subjects (35)")
    put("nLAAdhdRefSigCount", str(ss("ADHD", "lobeinr")["ref_sig"]), "LA5c ADHD: reference effects at p<0.05 ('the reference had none' = 0)")
    r = st("ADHD", "fornix", "ref")
    putm("nLAAdhdFornixRefD", f"{r['d']:.2f}", "LA5c ADHD fornix reference d (appendix.tex l.366 '-0.40')")
    putm("nLAAdhdFornixRefP", fmt_p_sci(r["p_perm"]), "LA5c ADHD fornix reference permutation p (appendix.tex l.366 'p=0.059')")
    for lab, m in meths:
        s = st("ADHD", "fornix", m)
        putm(f"nLAAdhdFornix{lab}D", f"{s['d']:.2f}", f"LA5c ADHD fornix d, {lab}")
        putm(f"nLAAdhdFornix{lab}P", fmt_p_sci(s["p_perm"]), f"LA5c ADHD fornix permutation p, {lab}" + {"DTI": " (appendix.tex l.366 'p=0.017')", "Ours": " (appendix.tex l.366 '0.042')"}.get(lab, ""))
    allq = [st("ADHD", roi, m)["q_perm"] for roi in LA5C_ROIS for m in ("ref", "dti", "inr", "lobeinr")]
    put("nLAAdhdFDRSigCount", str(sum(q < 0.05 for q in allq)), "LA5c ADHD: ROI x (reference + 3 methods) with BH q<0.05 ('nothing survived FDR' = 0)")
    # 'no effect absent from the reference survived FDR' (results.tex l.75): invented_q over all diagnoses and methods
    put("nLAInventedFDRCount", str(sum(ss(dx, m)["invented_q"] for dx in ("SCHZ", "BIPOLAR", "ADHD") for _, m in meths)),
        "LA5c: effects absent from the reference (p>=0.05) that a method has at q<0.05, all diagnoses and methods (results.tex l.75 = 0)")
    la5c_table_macros(put, co, meths, st, ss)
    return math_names, cmt


def la5c_table_macros(put, co, meths, st, ss):
    """LA5c values that the paper printed by hand: tab:la5c cells, results.tex LA5c paragraph, appendix app:la5c.

    Same source as la5c_macros (ext/ext_cohort_all.json, RESULTS.md 8a final / 8b / 8d / 8e / 8f); text-mode values."""
    cl = co["claims"]["all"]
    rows = (("False", "false fixels / WM voxel, 38-dir ref", "Fewer"),
            ("FalseCons", "false fixels / WM voxel vs consensus", "Fewer"),
            ("WeakCons", "weak 2nd-fibre recall, consensus", "Higher"),
            ("FAerr", "FA abs error, WM (CSD col = 6-dir DTI)", "Lower"),
            ("ACC", "fODF ACC", "Higher"))
    for key, claim, better in rows:
        c = cl["claims"][claim]
        first = "DTI" if key == "FAerr" else "CSD"
        for lab, m in ((first, "csd6"), ("INR", "inr"), ("Ours", "lobeinr")):
            put(f"nLA{key}{lab}", f"{c['mean'][m]:.3f}", f"LA5c tab:la5c '{claim}' mean, {lab}")
        for lab, vs in ((first, "vs_csd6"), ("INR", "vs_inr")):
            if key != "False":  # nLAFalseFewer{CSD,INR}Count already exist
                put(f"nLA{key}{better}{lab}Count", str(c[vs]["wins"]), f"LA5c tab:la5c Better column, '{claim}': LobeINR better than {lab}")
    put("nLAWeakMatchedHigherCount", str(cl["matched"]["consensus.csd6"]["wins"]),
        "LA5c tab:la5c Matched row: subjects where LobeINR's weak recall at CSD's false-fixel rate is higher (64)")
    fb = cl["fa_bias_signed"]
    for lab, m in (("DTI", "dti6"), ("INR", "inr"), ("Ours", "lobeinr")):
        put(f"nLAFABias{lab}", f"{fb[m]:+.3f}", f"LA5c WM FA bias (signed), {lab} (appendix '+0.027 (DTI +0.107, INR -0.003)')")
    put("nLAHalvesFalse", f"{cl['halves38']['wm_false']:.1f}",
        "LA5c reference reliability: false fixels / WM voxel of one 19-direction half scored against the other (appendix '1.5')")
    for dx, D in (("SCHZ", "Schz"), ("BIPOLAR", "Bp"), ("ADHD", "Adhd")):
        for lab, m in meths:
            s = ss(dx, m)
            put(f"nLA{D}MedianRatio{lab}", f"{s['median_ratio']:.2f}", f"LA5c {dx} adjusted: median effect ratio method/reference, {lab} (tab:la5c)")
            put(f"nLA{D}Kept{lab}", str(s["kept"]), f"LA5c {dx} adjusted: reference effects (p<0.05) kept at p<0.05, {lab} (tab:la5c)")
            put(f"nLA{D}Invented{lab}", str(s["invented"]), f"LA5c {dx} adjusted: effects at p<0.05 where the reference has p>=0.05, {lab} (tab:la5c)")
            if dx != "SCHZ":  # nLASchzSameSign* already exist
                put(f"nLA{D}SameSign{lab}", str(s["same_sign"]), f"LA5c {dx} adjusted: regions with the reference sign, {lab} (tab:la5c)")
    put("nLAMethodFDRSigCount", str(sum(st(dx, roi, m)["q_perm"] < 0.05 for dx in ("SCHZ", "BIPOLAR", "ADHD")
                                        for roi in LA5C_ROIS for _, m in meths)),
        "LA5c adjusted, six directions: (diagnosis x region x method) cells with BH q<0.05 (0: no method effect survived FDR)")
    cov = {dx: co["group"][dx]["covariates"] for dx in ("SCHZ", "BIPOLAR", "ADHD")}
    put("nLAConScanBPct", f"{100 * cov['SCHZ']['CONTROL']['on_35343']:.0f}", "LA5c: % of controls on scanner 35343 (the 116-subject scanner)")
    pats = [100 * cov[dx][dx]["on_35343"] for dx in cov]
    put("nLAPatScanBPctMin", f"{min(pats):.0f}", "LA5c: % of a patient group on scanner 35343, smallest over the three groups")
    put("nLAPatScanBPctMax", f"{max(pats):.0f}", "LA5c: % of a patient group on scanner 35343, largest over the three groups")
    put("nLASchzScanBN", str(co["group"]["SCHZ"]["adj_35343"]["n_pat"]), "LA5c: schizophrenia subjects on scanner 35343 (11)")
    put("nLASchzScanBRefSigCount", str(ss_scan(co, "SCHZ", "adj_35343")), "LA5c scanner 35343 alone: reference SCHZ effects at p<0.05 ('no schizophrenia effect' = 0)")
    eg = co["error_by_group"]

    def shift(dx, key):
        e = eg[dx][key]
        return 100 * e["adj"]["beta"] / e["CONTROL"], e["adj"]["p_perm"]
    bf = [shift("BIPOLAR", f"false fixels / WM voxel.{m}") for m in ("csd6", "inr", "lobeinr")]
    put("nLABpFalseShiftMin", f"{min(b for b, _ in bf):.0f}", "LA5c error by group: bipolar - control false fixels / WM voxel, adjusted, % of control mean, smallest over methods")
    put("nLABpFalseShiftMax", f"{max(b for b, _ in bf):.0f}", "LA5c error by group: same, largest over methods")
    af = [shift("ADHD", f"WM fa mae.{m}") for m in ("dti", "inr", "lobeinr")]
    put("nLAAdhdFAerrShiftMin", f"{min(-b for b, _ in af):.0f}", "LA5c error by group: ADHD - control WM FA abs error, adjusted, % lower than control, smallest over methods")
    put("nLAAdhdFAerrShiftMax", f"{max(-b for b, _ in af):.0f}", "LA5c error by group: same, largest over methods")


def ss_scan(co, dx, model):
    return co["group"][dx][model]["summary"]["fa.lobeinr"]["ref_sig"]


def sweep_at(sw, x0, key="lobe2_rec_weak"):
    xs = np.asarray(sw["wm_false"], float)
    if not (xs.min() <= x0 <= xs.max()):   # no silent clamping
        raise ValueError(f"sweep_at query {x0:.4f} outside sweep range [{xs.min():.4f}, {xs.max():.4f}]")
    o = np.argsort(xs)
    return float(np.interp(x0, xs[o], np.asarray(sw[key], float)[o]))


# ---------------- A2 = LobeINR + learned per-shell Gaussian noise (sigma per b0 / b1000 / b2000 / b3000), scored
# (held-out experiment, pre-registered), copied to results/<S>/sp6/{a2,a2ll}/metrics.json. A2-LL = A2
# without the lobe layer. Baseline consensus-reference sweeps: $CONS_ROOT/results/per_subject/<S>/sweep_<run>.json,
# copied to CONS. Frontier area = mean weak recall over the false-fixel band BAND (WM false fixels / voxel on
# the refit fod2fixel sweep, 11 thresholds, np.interp, trapezoid on 501 points); same functions as heldout_lsn
# code/analyze.py. Macro labels: Ours = A2, OursLL = A2-LL, Fixed = paper LobeINR (r2b, fixed weighting), FixedLL = tw40.
CONS = Path(os.environ.get("MIDL_CONS", str(MP / "consensus_ref/per_subject")))
A2_THR = [0.02, 0.04, 0.06, 0.08, 0.1, 0.12, 0.15, 0.2, 0.25, 0.3, 0.4]
A2_BAND = (0.30, 0.55)
A2_M = [("Ours", "a2"), ("OursLL", "a2ll"), ("Fixed", "r2b"), ("FixedLL", "tw40"), ("INR", "inr_msmtcsd"),
        ("MSMT", "msmt_csd"), ("NeSH", "nesh"), ("NODF", "nodf"), ("SP", "shorepred")]
A2_CLS = {"All": "weak all", "Mid": "weak 45-60", "Wide": "weak >=60"}
A2_REF = {"Full": "full", "Cons": "cons"}
A2_AREA = [f"Area{r}{c}" for r in A2_REF for c in A2_CLS]
A2_MATCH = [f"Rec{pt}{r}{c}" for pt in ("Forty", "AtINR") for r in A2_REF for c in A2_CLS]
A2_KEYS = A2_AREA + A2_MATCH + FULL_ROWS
A2_PRIMARY = {"EOne": ("INR", "AreaFullAll"), "ETwo": ("INR", "AreaConsMid"), "EThree": ("Fixed", "AreaFullAll")}
A2_MISSING = set()   # tractography scored with the final protocol for every method (phase 2)
A2_ABL = ["AreaFullAll", "AreaFullMid", "AreaConsMid", "AreaFullWide", "False", "ACCzero"]
TBD = "--"   # phase 2: tractography pending (rendered as a red [XXX] by \\nv)


def a2_curves(S, run):
    """{"full": {"x", cls...}, "cons": {...} or None} on the 11 paper thresholds (None if no sweep)."""
    sw = g(load(S, "sp6", run), "sweep", "refit_f2f")
    if not sw:
        return None
    assert list(sw["fmls_peak_value"]) == A2_THR, (S, run)
    full = {"x": sw["wm_false"], "weak all": sw["lobe2_rec_weak"], "weak 45-60": None, "weak >=60": None}
    cons = None
    if "cons weak all" in sw:          # heldout_lsn runs carry their own angle bins and consensus recall
        full.update({c: sw[f"orig {c}"] for c in ("weak 45-60", "weak >=60")})
        cons = {"x": sw["wm_false"], **{c: sw[f"cons {c}"] for c in A2_CLS.values()}}
    elif (CONS / S / f"sweep_{run}.json").exists():
        pts = json.loads((CONS / S / f"sweep_{run}.json").read_text())["points"]
        assert [p["thr"] for p in pts] == A2_THR, (S, run)
        assert max(abs(p["wm_false"] - a) for p, a in zip(pts, sw["wm_false"])) < 1e-9, (S, run)
        full.update({c: [p[f"orig {c}"] for p in pts] for c in ("weak 45-60", "weak >=60")})
        cons = {"x": sw["wm_false"], "weak all": [p["cons all weak"] for p in pts],
                **{c: [p[f"cons {c}"] for p in pts] for c in ("weak 45-60", "weak >=60")}}
    return {"full": full, "cons": cons}


def _a2_interp(c, cls, x0):
    x, y = np.asarray(c["x"], float), np.asarray(c[cls], float)
    o = np.argsort(x)
    return np.interp(x0, x[o], y[o])


def a2_area(c, cls):
    if c is None or c.get(cls) is None:
        return None
    xs = np.linspace(A2_BAND[0], A2_BAND[1], 501)
    trapz = getattr(np, "trapezoid", None) or np.trapz   # numpy < 2 has only trapz
    return float(trapz(_a2_interp(c, cls, xs), xs) / (A2_BAND[1] - A2_BAND[0]))


def one_area(sw, band):
    """ss1000 frontier area: mean weak recall over band (same interpolation and trapezoid as a2_area)."""
    if not sw:
        return None
    c = {"x": sw["wm_false"], "weak all": sw["lobe2_rec_weak"]}
    xs = np.linspace(band[0], band[1], 501)
    trapz = getattr(np, "trapezoid", None) or np.trapz
    return float(trapz(_a2_interp(c, "weak all", xs), xs) / (band[1] - band[0]))


def a2_at(c, cls, x0):
    """Recall at false rate x0; None outside the sweep (no extrapolation)."""
    if c is None or c.get(cls) is None or x0 is None:
        return None
    x = np.asarray(c["x"], float)
    return float(_a2_interp(c, cls, x0)) if x.min() <= x0 <= x.max() else None


def a2_x_at_recall(c, cls, y0):
    """False rate where the curve reaches recall y0 (both monotone in the threshold); None outside the sweep."""
    if c is None or y0 is None:
        return None
    x, y = np.asarray(c["x"], float), np.asarray(c[cls], float)
    o = np.argsort(y)
    return float(np.interp(y0, y[o], x[o])) if y.min() <= y0 <= y.max() else None


def a2_macros(put):
    """\\nE..., \\nLsn..., \\nAbl{Learned,Fixed}..., \\nAblLL..., \\nAblNoise..., \\nSigma/Weight/Share... macros (A2, sp6).

    Returns (subjects, TBD macro names)."""
    subs = [S for S in HO if load(S, "sp6", "a2")]
    tbd = []

    def put_tbd(name, where):
        tbd.append(name)
        put(name, TBD, where + " [pending: tractography, phase 2]")

    lab_subs = {lab: [S for S in subs if not (lab == "SP" and S in SP_TRAIN)] for lab, _ in A2_M}
    run_of = dict(A2_M)
    cur = {(lab, S): a2_curves(S, run) for lab, run in A2_M for S in lab_subs[lab]}
    inr_def = {S: g(load(S, "sp6", "inr_msmtcsd"), "summary", "wm_false") for S in subs}
    notcov = [(lab, S, r) for (lab, S), c in cur.items() if c for r in ("full", "cons")
              if c[r] and not (min(c[r]["x"]) <= A2_BAND[0] and max(c[r]["x"]) >= A2_BAND[1])]

    def val(lab, S, key):
        run, c = run_of[lab], cur.get((lab, S))
        if key in A2_MISSING:
            return None
        if key in MET:
            m, t = load(S, "sp6", run), load(S, "sp6", run, "tracto")
            if m is None and t is None and key != "FBC":
                return None
            return MET[key][0](m or {}, t or {}, S, run)
        if c is None:
            return None
        if key.startswith("Area"):
            ref, cls = A2_REF[key[4:8]], A2_CLS[key[8:]]
            return a2_area(c[ref], cls)
        pt, rest = ("Forty", key[8:]) if key.startswith("RecForty") else ("AtINR", key[8:])
        ref, cls = A2_REF[rest[:4]], A2_CLS[rest[4:]]
        return a2_at(c[ref], cls, 0.40 if pt == "Forty" else inr_def.get(S))

    per = {(lab, key): {S: v for S in lab_subs[lab] if (v := val(lab, S, key)) is not None} for lab, _ in A2_M for key in A2_KEYS}
    # A2 false fixels at paper LobeINR's recall (r2b's all-weak full-reference recall at fod2fixel 0.1) vs r2b's default false
    far = {}
    for S in subs:
        y0 = f2f01(load(S, "sp6", "r2b") or {}, "lobe2_rec_weak")
        x = a2_x_at_recall((cur.get(("Ours", S)) or {}).get("full"), "weak all", y0)
        if x is not None:
            far[S] = x
    per[("Ours", "FalseAtFixedRecall")] = far
    per[("Fixed", "FalseAtFixedRecall")] = dict(per[("Fixed", "False")])
    DUMP["sp6_a2block"] = {f"{lab}|{key}": v for (lab, key), v in per.items()}

    def hib(key):
        if key == "FalseAtFixedRecall":
            return False
        return not MET[key][2] if key in MET else True

    def fmt_of(key):
        return MET[key][1] if key in MET else "{:.3f}"

    def pairs(lab, key):
        a, b = per[("Ours", key)], per[(lab, key)]
        common = [S for S in lab_subs[lab] if S in a and S in b]
        return [a[S] for S in common], [b[S] for S in common]

    def test(lab, key):
        x, y = pairs(lab, key)
        return wil(x, y) if len(x) >= MIN_TEST_N else None, len(x)

    # ---- primary E1-E3: Holm over the three
    prim = {e: test(lab, key) for e, (lab, key) in A2_PRIMARY.items()}
    hp = dict(zip(prim, holm([prim[e][0] for e in prim])))
    # ---- secondary: BH within each evaluation level over A2 vs {Fixed, FixedLL, INR, MSMT, NeSH, NODF}; SHOREPred its own
    # family (as the paper); A2 vs A2-LL only in the ablation family
    sec = []
    for lab, _ in A2_M:
        if lab in ("Ours", "OursLL"):
            continue
        for key in A2_KEYS + (["FalseAtFixedRecall"] if lab == "Fixed" else []):
            if (lab, key) in A2_PRIMARY.values() or key in A2_MISSING:
                continue
            fam = "SP" if lab == "SP" else (LEVEL.get(key, "fixel"))
            p, n_ = test(lab, key)
            sec.append((lab, key, fam, p, n_))
    adj = {(lab, key): (hp[e], prim[e][1], "primary") for e, (lab, key) in A2_PRIMARY.items()}
    for fam in sorted({t[2] for t in sec}):
        ts = [t for t in sec if t[2] == fam]
        for t, q in zip(ts, bh([t[3] for t in ts])):
            adj[(t[0], t[1])] = (q, t[4], fam)
    # ---- macros: n, band
    put("nLsnN", str(len(subs)), "A2: held-out subjects with A2 scored (sp6)")
    for lab, _ in A2_M:
        if lab in ("SP", "NODF"):
            put(f"nLsn{lab}N", str(len([S for S in lab_subs[lab] if per[(lab, 'AreaFullAll')].get(S) is not None])), f"A2 block: subjects with {lab}")
    put("nBandLow", f"{A2_BAND[0]:.2f}", "frontier band lower edge (false fixels / WM voxel; pre-registered from dev)")
    put("nBandHigh", f"{A2_BAND[1]:.2f}", "frontier band upper edge")
    put("nBandNotCoveredCount", str(len(notcov)), "method x subject x reference sweeps that do not span the band (held flat)")
    # ---- primary endpoint macros
    for e, (lab, key) in A2_PRIMARY.items():
        x, y = pairs(lab, key)
        d = [a - b for a, b in zip(x, y)]
        what = {"EOne": "E1 A2 vs INR-MSMT-CSD, frontier area all weak, full ref",
                "ETwo": "E2 A2 vs INR-MSMT-CSD, frontier area weak 45-60, consensus ref",
                "EThree": "E3 A2 vs paper LobeINR (r2b), frontier area all weak, full ref"}[e]
        put(f"n{e}Ours", fmt_ms(x, "{:.3f}"), f"{what}: A2")
        put(f"n{e}{lab}", fmt_ms(y, "{:.3f}"), f"{what}: {lab}")
        put(f"n{e}Diff", fmt_ms(d, "{:+.3f}"), f"{what}: A2 - {lab}, mean +- SD over subjects")
        put(f"n{e}RelPct", f"{100 * (np.mean(x) / np.mean(y) - 1):.0f}" if d else "--",
            f"{what}: relative difference, mean(A2) / mean({lab}) - 1, % (paired subjects)")
        put(f"n{e}DiffMin", f"{min(d):+.3f}" if d else "--", f"{what}: smallest per-subject difference")
        put(f"n{e}DiffMax", f"{max(d):+.3f}" if d else "--", f"{what}: largest per-subject difference")
        put(f"n{e}Count", str(sum(v > 0 for v in d)), f"{what}: subjects with A2 higher")
        put(f"n{e}N", str(len(d)), f"{what}: paired subjects")
        put(f"n{e}PRaw", fmt_p(prim[e][0], prim[e][1]), f"{what}: raw exact Wilcoxon p (diagnostic)")
        put(f"n{e}P", fmt_p(hp[e], prim[e][1]), f"{what}: Holm p over E1-E3 (primary)")
    # claim rule (b): A2's curve at or above INR-MSMT-CSD's at every sampled point in the band
    for e, ref, cls in (("EOne", "full", "weak all"), ("ETwo", "cons", "weak 45-60")):
        ok = 0
        for S in subs:
            ca, cb = (cur.get(("Ours", S)) or {}).get(ref), (cur.get(("INR", S)) or {}).get(ref)
            if ca and cb:
                xs = sorted({A2_BAND[0], A2_BAND[1]} | {v for v in list(ca["x"]) + list(cb["x"]) if A2_BAND[0] <= v <= A2_BAND[1]})
                ok += int(bool(((_a2_interp(ca, cls, xs) - _a2_interp(cb, cls, xs)) >= 0).all()))
        put(f"n{e}AboveCount", str(ok), f"{e}: subjects whose A2 {ref} {cls} curve is at or above INR-MSMT-CSD's at every sampled point in the band (claim rule b)")
    # ---- table cells + secondary q / count / diff (A2 vs each baseline)
    for lab, _ in A2_M:
        for key in A2_KEYS + (["FalseAtFixedRecall"] if lab in ("Ours", "Fixed") else []):
            where = f"A2 block sp6, {lab}, {key}"
            if key in A2_MISSING and lab in ("Ours", "OursLL"):
                put_tbd(f"nLsn{lab}{key}", where)
                continue
            v = per[(lab, key)]
            full = len(v) == len(lab_subs[lab])   # a cell shows a value only if it covers the method's whole subject set
            h, n_, fam = adj.get((lab, key), (None, 0, None))
            star = lab != "Ours" and h is not None and h < 0.05 and n_ >= MIN_TEST_N
            put(f"nLsn{lab}{key}", (fmt_ms(list(v.values()), fmt_of(key)) if full else "--") + ("\\nsig{}" if star else ""),
                f"{where} (n={len(v)}; * = q < 0.05 vs A2, family {fam})")
            if lab in ("Ours", "OursLL"):
                continue
            if key in A2_MISSING:
                for sfx in ("Q", "Diff", "Better"):
                    put_tbd(f"nLsn{lab}{key}{sfx}", where + f" {sfx}")
                continue
            x, y = pairs(lab, key)
            d = [a - b for a, b in zip(x, y)]
            put(f"nLsn{lab}{key}Q", fmt_p(h, n_), f"{where}: A2 vs {lab} " + ("Holm p (primary)" if fam == "primary" else f"BH q within family {fam}"))
            put(f"nLsn{lab}{key}Diff", fmt_ms(d, fmt_of(key).replace("{:", "{:+")), f"{where}: A2 - {lab}")
            put(f"nLsn{lab}{key}Better", str(sum((a > b) if hib(key) else (a < b) for a, b in zip(x, y))),
                f"{where}: subjects where A2 is better (of {len(d)})")
    # ---- 2 x 2 ablation (lobe layer on/off x fixed/learned noise): BH over its own 2 effects x A2_ABL tests
    cell = {"LearnedLobe": "Ours", "LearnedNoLobe": "OursLL", "FixedLobe": "Fixed", "FixedNoLobe": "FixedLL"}
    abl = []
    for eff, lab in (("LL", "OursLL"), ("Noise", "Fixed")):
        for key in A2_ABL:
            p, n_ = test(lab, key)
            abl.append((eff, lab, key, p, n_))
    aq = {(t[0], t[2]): q for t, q in zip(abl, bh([t[3] for t in abl]))}
    for c, lab in cell.items():
        for key in A2_ABL:
            put(f"nAbl{c}{key}", fmt_ms(list(per[(lab, key)].values()), fmt_of(key)), f"2x2 ablation cell {c} ({run_of[lab]}), {key}, held-out sp6")
    for eff, lab, key, p, n_ in abl:
        x, y = pairs(lab, key)
        d = [a - b for a, b in zip(x, y)]
        what = {"LL": "lobe-layer effect within learned noise (A2 - A2-LL)", "Noise": "noise effect within lobe layer on (A2 - r2b)"}[eff]
        put(f"nAbl{eff}{key}Diff", fmt_ms(d, fmt_of(key).replace("{:", "{:+")), f"2x2 ablation: {what}, {key}")
        if (eff, key) in (("LL", "False"), ("Noise", "AreaConsMid")):
            rel = 100 * (np.mean(x) / np.mean(y) - 1) * (1 if hib(key) else -1)
            put(f"nAbl{eff}{key}RelPct", f"{rel:.0f}" if d else "--",
                f"2x2 ablation: {what}, {key}: relative improvement over the base cell {run_of[lab]}, "
                f"(mean(A2) / mean({run_of[lab]}) - 1) %, sign flipped when lower is better (= % reduction)")
        put(f"nAbl{eff}{key}Better", str(sum((a > b) if hib(key) else (a < b) for a, b in zip(x, y))), f"2x2 ablation: {what}, {key}: subjects where A2 is better (of {len(d)})")
        put(f"nAbl{eff}{key}Q", fmt_p(aq[(eff, key)], n_), f"2x2 ablation: {what}, {key}: BH q within the ablation family ({len(abl)} tests)")
    # ---- lobe layer in tractography (A2 vs A2-LL): Dice all / focus / FBC, BH over these three (own family; the 2x2
    # ablation family above is unchanged)
    tl = [(key,) + test("OursLL", key) for key in ("DiceAll", "DiceFocus", "FBC")]
    for (key, p, n_), q in zip(tl, bh([t[1] for t in tl])):
        x, y = pairs("OursLL", key)
        d = [a - b for a, b in zip(x, y)]
        where = f"A2 block sp6, OursLL, {key}"
        put(f"nLsnOursLL{key}Q", fmt_p(q, n_), f"{where}: A2 vs A2-LL, BH q over the 3 tract tests (lobe layer in tractography)")
        put(f"nLsnOursLL{key}Diff", fmt_ms(d, fmt_of(key).replace("{:", "{:+")), f"{where}: A2 - A2-LL")
        put(f"nLsnOursLL{key}Better", str(sum((a > b) if hib(key) else (a < b) for a, b in zip(x, y))),
            f"{where}: subjects where A2 is better (of {len(d)})")
    # ---- TractSeg Dice (TractSeg run on each method's fODF peaks vs on the reference): cells only, not tested
    for lab, run in A2_M:
        v = [g(load(S, "sp6", run, "tracto"), "tractseg", "dice_mean") for S in lab_subs[lab]]
        put(f"nLsn{lab}DiceTSG", fmt_ms([x for x in v if x is not None], "{:.3f}"), f"A2 block sp6, {lab}, TractSeg Dice (cells only)")
    # ---- learned noise: sigma / network weight / loss share per group at the last epoch (lsn.jsonl), A2
    grp = [("BOne", 0), ("BTwo", 1), ("BThree", 2), ("BZero", 3)]   # lsn order: b1000, b2000, b3000, b0
    lsn = {S: g(load(S, "sp6", "a2"), "lsn") for S in subs}
    lsn = {S: v for S, v in lsn.items() if v}
    put("nSigmaN", str(len(lsn)), "A2 subjects with learned-noise logs")
    for nm, key, f in (("Sigma", "sigma", "{:.4f}"), ("Weight", "w", "{:.2f}"), ("Share", "share", "{:.2f}")):
        for gname, i in grp:
            v = [lsn[S][key][i] for S in lsn]
            put(f"n{nm}{gname}", f.format(np.mean(v)) if v else "--", f"A2 learned {key} {gname}, mean over subjects (epoch {sorted({lsn[S]['epoch'] for S in lsn})})")
            put(f"n{nm}{gname}Min", f.format(min(v)) if v else "--", f"A2 learned {key} {gname}, min over subjects")
            put(f"n{nm}{gname}Max", f.format(max(v)) if v else "--", f"A2 learned {key} {gname}, max over subjects")
    dl = [abs(a - b) for S in subs if lsn.get(S) and g(load(S, "sp6", "a2ll"), "lsn")
          for a, b in zip(lsn[S]["sigma"], load(S, "sp6", "a2ll")["lsn"]["sigma"])]
    put("nSigmaLLMaxAbsDiff", f"{max(dl):.4f}" if dl else "--", "largest |sigma(A2) - sigma(A2-LL)| over subjects and groups")
    return subs, tbd


PROTO = Path(os.environ["MIDL_PROTO"])


def protocol_macros(put):
    """Appendix J (direction-count sweep, one subject): leads, false fixels and MSMT-CSD-equivalent counts."""
    d = json.loads(PROTO.read_text())
    dirs = sorted({int(k.split("@")[1]) for k in d if k.startswith("A2 @")})
    a = lambda lab, key: d[lab][key]  # noqa: E731
    lead = lambda n: a(f"A2 @{n}", "area full weak all") - a(f"INR-MSMT-CSD @{n}", "area full weak all")  # noqa: E731
    where = f"appendix app:protocol ({PROTO.name})"
    put("nProtoLeadSix", f"{lead(dirs[0]):.2f}", where + ": A2 - INR all-weak area, full ref, at the lowest count")
    put("nProtoLeadMax", f"{lead(dirs[-1]):.2f}", where + ": A2 - INR all-weak area, full ref, at the highest count")
    put("nProtoMSMTFalseMax", f"{a(f'MSMT-CSD l8 @{dirs[-1]}', 'default_false full'):.2f}", where + ": MSMT-CSD l8 false/WM vox at the highest count")
    put("nProtoOursFalseMax", f"{a(f'A2 @{dirs[-1]}', 'default_false full'):.2f}", where + ": A2 false/WM vox at the highest count")
    put("nProtoINRFalseMax", f"{a(f'INR-MSMT-CSD @{dirs[-1]}', 'default_false full'):.2f}", where + ": INR false/WM vox at the highest count")
    eq = d[f"A2 @{dirs[0]}"]["N_msmt_l8_equiv"]
    put("nProtoEquivAll", f"{round(eq['area full weak all']):d}", where + ": MSMT-CSD l8 count matching A2 at 6, all-weak full area")
    put("nProtoEquivNarrow", f"{round(eq['area cons weak 45-60']):d}", where + ": MSMT-CSD l8 count matching A2 at 6, 45-60 reliable area")
    key = "area cons weak 45-60"
    beat = [n for n in dirs if a(f"MSMT-CSD l8 @{n}", key) > a(f"A2 @{n}", key)]
    first = next(n for n in dirs if all(m in beat for m in dirs if m >= n))
    put("nProtoMSMTAboveFrom", f"{first:d}", where + ": first count from which MSMT-CSD l8 exceeds A2 at the same count (45-60 reliable area)")


def main():
    ap = argparse.ArgumentParser(description="Write numbers.tex and numbers_map.md")
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT, help="output directory (default: $NUMBERS_OUT)")
    args = ap.parse_args()
    macros, mp = {}, []

    def put(name, val, where):
        macros[name] = val
        mp.append((name, val, where))

    def values(T, run, key, subs, root="results"):
        if run == "nodf":
            subs = [S for S in subs if S in NODF_SUBJ(T)]   # NODF: the subjects with a NODF fit in this setting
        out = {}
        for S in subs:
            m, t = load(S, T, run, root=root), load(S, T, run, "tracto")
            if m is None and t is None and key != "FBC":
                continue
            v = MET[key][0](m or {}, t or {}, S, run)
            if v is not None:
                out[S] = v
        if len(out) < len(subs):
            return {}   # a cell shows a value only if it covers the table's whole subject set (no silently mixed n)
        return out

    included = [S for S in HO if load(S, "sp6", "r2b") or load(S, "sp6", "inr_msmtcsd")]
    n = len(included)
    put("nHeldoutN", str(n), "n held-out subjects in the tables (all methods except NODF and SHOREPred)")
    put("nNODFN", str(len([S for S in included if S in NODF_SUBJ("sp6")])), "held-out subjects with NODF fits (NODF cells and points use these only)")
    # ---------------- primary endpoints + text numbers (R2b vs INR)
    ours, inr = {}, {}
    pf, pw = [], []
    for S in included:
        a, b = load(S, "sp6", "r2b"), load(S, "sp6", "inr_msmtcsd")
        if not (a and b):
            continue
        if g(a, "summary", "wm_false") is not None and g(b, "summary", "wm_false") is not None:
            pf.append((a["summary"]["wm_false"], b["summary"]["wm_false"]))
        sa, sb = g(a, "sweep", "refit_f2f"), g(b, "sweep", "refit_f2f")
        if sa and sb:
            k = list(sb["fmls_peak_value"]).index(0.1)
            pw.append((sweep_at(sa, sb["wm_false"][k]), sb["lobe2_rec_weak"][k]))
    # no longer primary (experiments.tex: primaries are E1-E3): P1 = the ("False", "INR") cell test of the R2b fixel family,
    # P2 joins that family as ("PrimaryWeakMatched", "INR"); their macros (BH q) are written after the families below
    p2 = wil(*zip(*pw)) if len(pw) >= MIN_TEST_N else None
    put("nPrimaryFalseOurs", fmt_ms([x for x, _ in pf], "{:.3f}"), "abstract.tex l.10 'from [XXX] to [XXX]' (2nd: ours)")
    put("nPrimaryFalseINR", fmt_ms([y for _, y in pf], "{:.3f}"), "abstract.tex l.10 'from [XXX]' (1st: INR)")
    put("nPrimaryWeakMatchedOurs", fmt_ms([x for x, _ in pw], "{:.3f}"), "P2: R2b weak recall at INR's false/vox")
    put("nPrimaryWeakMatchedINR", fmt_ms([y for _, y in pw], "{:.3f}"), "P2: INR weak recall at threshold 0.1")
    put("nPrimaryWeakMatchedDiff", fmt_ms([x - y for x, y in pw], "{:+.3f}"), "abstract.tex l.11 'changed by [XXX]'; discussion.tex l.6 held-out shift")
    # per-subject consistency (descriptive sign counts, reported next to the p-values)
    put("nPrimaryFalseFewerCount", str(sum(x < y for x, y in pf)), "subjects where ours has fewer WM false fixels than INR")
    put("nPrimaryFalseFewerN", str(len(pf)), "subjects with both P1 values")
    put("nPrimaryWeakMatchedHigherCount", str(sum(x > y for x, y in pw)), "subjects where ours has higher matched weak recall than INR")
    put("nPrimaryWeakMatchedHigherN", str(len(pw)), "subjects with both P2 values")
    # weak recall at 0.40 false/vox (results 5.3) + curve-above count vs NoLobe
    w40 = {lab: [] for lab in ("Ours", "NoLobe", "INR")}
    above, cnt = 0, 0
    po = []
    for S in included:
        sw = {lab: g(load(S, "sp6", run), "sweep", "refit_f2f") for lab, run in (("Ours", "r2b"), ("NoLobe", "tw40"), ("INR", "inr_msmtcsd"))}
        for lab, s in sw.items():
            if s:
                w40[lab].append(sweep_at(s, 0.40))
        if sw["Ours"] and sw["INR"]:
            po.append((sweep_at(sw["Ours"], 0.40), sweep_at(sw["INR"], 0.40)))
        if sw["Ours"] and sw["NoLobe"]:
            xs = np.linspace(0.3, 0.6, 31)
            cnt += 1
            above += int(np.mean([sweep_at(sw["Ours"], x) - sweep_at(sw["NoLobe"], x) for x in xs]) > 0)
    # ---------------- secondary families: BH FDR within each evaluation level over every sp6 Ours-vs-baseline comparison
    # the paper reports (tab:full cells + the weak-recall-at-0.40 text comparison). Ours vs INR on False is primary P1
    # and takes the primary Holm p.
    cells, sec = {}, []
    for key in FULL_ROWS:
        ours = values("sp6", "r2b", key, included)
        for lab, run in MAIN_M:
            v = values("sp6", run, key, included)
            cells[(key, lab)] = v
            if lab != "Ours":
                common = [S for S in v if S in ours]
                pp = wil([ours[S] for S in common], [v[S] for S in common]) if len(common) >= MIN_TEST_N else None
                sec.append((key, lab, LEVEL[key], pp, len(common)))
    sec.append(("CurveWeakAtForty", "INR", "fixel", wil(*zip(*po)) if len(po) >= MIN_TEST_N else None, len(po)))
    sec.append(("PrimaryWeakMatched", "INR", "fixel", p2, len(pw)))
    adj = {}
    for lv in sorted({t[2] for t in sec}):
        fam = [t for t in sec if t[2] == lv]
        for t, h in zip(fam, bh([t[3] for t in fam])):
            adj[(t[0], t[1])] = (h, t[4])

    def sec_p(k, lab):
        return adj.get((k, lab), (None, 0))[0]

    def sec_n(k, lab):
        return adj.get((k, lab), (None, 0))[1]

    put("nPrimaryFalseP", fmt_p(sec_p("False", "INR"), sec_n("False", "INR")),
        "R2b vs INR WM false/vox: BH q in the R2b sp6 fixel family (secondary; was Holm over P1/P2)")
    put("nPrimaryWeakMatchedP", fmt_p(sec_p("PrimaryWeakMatched", "INR"), sec_n("PrimaryWeakMatched", "INR")),
        "R2b vs INR weak recall at INR's false/vox: BH q in the R2b sp6 fixel family (secondary; was Holm over P1/P2)")

    for grp, rows, loc in (("Main", MAIN_ROWS, "results.tex tab:main"), ("Full", FULL_ROWS, "appendix.tex tab:full")):
        for key in rows:
            for lab, run in MAIN_M:
                v = list(cells[(key, lab)].values())
                h = sec_p(key, lab)
                star = lab != "Ours" and h is not None and h < 0.05 and sec_n(key, lab) >= MIN_TEST_N
                put(f"n{grp}{lab}{key}", fmt_ms(v, MET[key][1]) + ("\\nsig{}" if star else ""), f"{loc}, row {key}, column {lab} (n={len(v)})")
    # ACC change ours vs INR (abstract), NRMSE b3000 + ACC + false with p (results 5.2)
    acc = [(load(S, "sp6", "r2b")["summary"].get("acc_l0"), load(S, "sp6", "inr_msmtcsd")["summary"].get("acc_l0"))
           for S in included if load(S, "sp6", "r2b") and load(S, "sp6", "inr_msmtcsd")]
    acc = [x for x in acc if None not in x]
    put("nTextACCOurs", fmt_ms([x for x, _ in acc], "{:.3f}"), "abstract.tex l.10 ACC 'to [XXX]'; results.tex l.28 ACC [XXX]")
    put("nTextACCINR", fmt_ms([y for _, y in acc], "{:.3f}"), "abstract.tex l.10 ACC 'from [XXX]'; results.tex l.28 ([XXX], ...)")
    put("nTextACCP", fmt_p(sec_p("ACCzero", "INR"), sec_n("ACCzero", "INR")), "results.tex l.28 ACC q (secondary, BH within the fODF level)")
    for lab in w40:
        put(f"nCurveWeakAtFortyFalse{lab}", fmt_ms(w40[lab], "{:.3f}"), f"results.tex l.59 weak recall at 0.40 false/vox, {lab}")
    put("nCurveWeakAtFortyFalseP", fmt_p(sec_p("CurveWeakAtForty", "INR"), sec_n("CurveWeakAtForty", "INR")),
        "results.tex l.59 q (Ours vs INR at 0.40; secondary, BH within the fixel level)")
    put("nCurveAboveCount", str(above), "results.tex l.59 'lay above ... in [XXX] of' (mean gap over false/vox 0.3-0.6 > 0)")
    put("nCurveAboveN", str(cnt), "results.tex l.59 '... of 6 subjects' (replace 6)")
    # native lobe-layer readout (summary.own_false / own_f1), held-out
    for lab, run in (("Ours", "r2b"), ("NoLobe", "tw40")):
        fl, f1 = [], []
        for S in included:
            m = load(S, "sp6", run)
            if m and g(m, "summary", "own_false") is not None:
                fl.append(m["summary"]["own_false"])
                f1.append(m["summary"]["own_f1"])
        put(f"nNativeFalse{lab}", fmt_ms(fl, "{:.3f}"), f"results.tex native readout: false fixels per WM voxel, {lab}")
        put(f"nNativeFone{lab}", fmt_ms(f1, "{:.3f}"), f"results.tex native readout: F1, {lab}")
    # tractography text (results 5.4)
    for lab, run in (("Ours", "a2"), ("INR", "inr_msmtcsd")):
        put(f"nTrackDice{lab}", fmt_ms(list(values("sp6", run, "DiceAll", included).values()), "{:.3f}"), f"results.tex l.67 bundle Dice {lab}; abstract.tex l.10")
        put(f"nTrackFBC{lab}", fmt_ms(list(values("sp6", run, "FBC", included).values()), "{:.1f}"), f"results.tex l.67 FBC {lab}")
    put("nTrackDiceP", fmt_p(sec_p("DiceAll", "INR"), sec_n("DiceAll", "INR")), "results.tex l.67 q (bundle Dice; secondary, BH within the tract level)")
    # per-bundle Dice, A2 (Ours) vs INR-MSMT-CSD: tracto_final.json tdi_dice_per_bundle; bundles with a Dice for both
    # methods in every held-out subject; exact paired Wilcoxon per bundle, BH over the bundles (own family)
    bper = {r: {S: g(load(S, "sp6", r, "tracto"), "tdi_dice_per_bundle") or {} for S in included} for r in ("a2", "inr_msmtcsd")}
    bnames = sorted(set.intersection(*[set(k for k, v in bper[r][S].items() if v is not None) for r in bper for S in included])) if included else []
    rows = []
    for b in bnames:
        x, y = [bper["a2"][S][b] for S in included], [bper["inr_msmtcsd"][S][b] for S in included]
        rows.append({"bundle": b, "diff": float(np.mean(np.array(x) - np.array(y))), "p": wil(x, y) if len(x) >= MIN_TEST_N else None})
    DUMP["bundles_a2_vs_inr"] = rows
    bt = Path("/nonexistent") if TRACTO_PENDING or not rows else MP / "results"   # bt.exists(): bundle results available
    nsig, ntot = "--", "--"
    if bt.exists():
        ntot = str(len(rows))
        qs = bh([r["p"] for r in rows])   # BH over the bundles (own family)
        for r, q in zip(rows, qs):
            r["q"] = q
        nsig = str(sum(1 for q in qs if q is not None and q < 0.05))
    put("nTrackBundlesSig", nsig, "appendix bundles: bundles with BH q < 0.05, Ours vs INR (BH over the bundles)")
    nbetter = "--"
    if bt.exists():
        nbetter = str(sum(1 for r in rows if float(r["diff"]) > 0))
    put("nTrackBundlesOursHigher", nbetter, "appendix bundles: bundles where mean Ours Dice > INR Dice")
    put("nTrackBundlesTotal", ntot, "results.tex l.67 (2nd)")
    # ---------------- lobe layer: operating point vs curve lift (held-out, seed 0). Operating point: ours - no-lobe WM false
    # fixels at fod2fixel 0.1. Lift: weak recall of ours and of no-lobe, each read on its own refit sweep at INR-MSMT-CSD's
    # false fixels (threshold 0.1), as in primary endpoint 2.
    opf, lw = [], []
    for S in included:
        a, b, c = load(S, "sp6", "r2b"), load(S, "sp6", "tw40"), load(S, "sp6", "inr_msmtcsd")
        if a and b and g(a, "summary", "wm_false") is not None and g(b, "summary", "wm_false") is not None:
            opf.append(a["summary"]["wm_false"] - b["summary"]["wm_false"])
        sa, sb, sc = g(a, "sweep", "refit_f2f"), g(b, "sweep", "refit_f2f"), g(c, "sweep", "refit_f2f")
        if sa and sb and sc:
            x0 = sc["wm_false"][list(sc["fmls_peak_value"]).index(0.1)]
            lw.append((sweep_at(sa, x0), sweep_at(sb, x0)))
    put("nLiftFalseDiff", fmt_ms(opf, "{:+.3f}"), "ours - no-lobe WM false fixels / voxel at fod2fixel 0.1 (held-out, seed 0)")
    put("nLiftFalseFewerCount", str(sum(x < 0 for x in opf)), "subjects where ours has fewer false fixels than no-lobe")
    put("nLiftFalseN", str(len(opf)), "subjects with both")
    put("nLiftWeakOurs", fmt_ms([x for x, _ in lw], "{:.3f}"), "ours weak recall at INR-MSMT-CSD's false fixels")
    put("nLiftWeakNoLobe", fmt_ms([y for _, y in lw], "{:.3f}"), "no-lobe weak recall at INR-MSMT-CSD's false fixels")
    put("nLiftWeakDiff", fmt_ms([x - y for x, y in lw], "{:+.3f}"), "ours - no-lobe weak recall at INR-MSMT-CSD's false fixels")
    put("nLiftWeakHigherCount", str(sum(x > y for x, y in lw)), "subjects where ours is higher there")
    put("nLiftWeakN", str(len(lw)), "subjects with all three sweeps")
    # ---------------- lobe-layer gap over seeds (held-out, sp6): per seed k, ours_sk - nolobe_sk for WM false/vox
    # (fod2fixel 0.1) and for weak recall at matched false (ours' sweep read at no-lobe's false/vox at threshold 0.1);
    # per subject mean and SD over seeds; macros = mean +- SD over subjects of the per-subject means, and the mean
    # per-subject seed SD. Main-table values stay seed 0.
    gf, gw, sf, sw_ = [], [], [], []
    for S in included:
        df, dw = [], []
        for k in range(10):
            a, b = load(S, "sp6", "r2b" if k == 0 else f"r2b_s{k}"), load(S, "sp6", "tw40" if k == 0 else f"tw40_s{k}")
            if not (a and b):
                continue
            if g(a, "summary", "wm_false") is not None and g(b, "summary", "wm_false") is not None:
                df.append(a["summary"]["wm_false"] - b["summary"]["wm_false"])
            sa, sb = g(a, "sweep", "refit_f2f"), g(b, "sweep", "refit_f2f")
            if sa and sb:
                i = list(sb["fmls_peak_value"]).index(0.1)
                dw.append(sweep_at(sa, sb["wm_false"][i]) - sb["lobe2_rec_weak"][i])
        if len(df) >= 2:
            gf.append(float(np.mean(df))); sf.append(float(np.std(df, ddof=1)))
        if len(dw) >= 2:
            gw.append(float(np.mean(dw))); sw_.append(float(np.std(dw, ddof=1)))
    put("nGapSeedSubjects", str(len(gf)), "held-out subjects with >= 2 seeds of ours and no-lobe")
    put("nGapFalse", fmt_ms(gf, "{:+.3f}"), "ours - no-lobe WM false/vox (fod2fixel 0.1): mean over seeds per subject, mean +- SD over subjects")
    put("nGapFalseSeedSD", fmt_ms(sf, "{:.3f}") if len(sf) < 2 else f"{np.mean(sf):.3f}", "mean per-subject seed SD of that gap")
    put("nGapWeakMatched", fmt_ms(gw, "{:+.3f}"), "ours - no-lobe weak recall at no-lobe's false/vox (threshold 0.1): seed mean per subject, mean +- SD over subjects")
    put("nGapWeakMatchedSeedSD", fmt_ms(sw_, "{:.3f}") if len(sw_) < 2 else f"{np.mean(sw_):.3f}", "mean per-subject seed SD of that gap")
    # ---------------- single shell (ss3000)
    singles = [S for S in HO if any(load(S, "ss3000", r) for _, r in SINGLE_M)]
    put("nSingleN", str(len(singles)), "appendix.tex tab:single caption n")
    for lab, run in SINGLE_M:
        for key in SINGLE_ROWS:
            v = list(values("ss3000", run, key, singles).values())
            put(f"nSingle{lab}{key}", fmt_ms(v, MET[key][1]), f"appendix.tex tab:single, row {lab}, column {key} (n={len(v)})")
    # ---------------- single shell b=1000 (ss1000): cells vs both references; secondary single-shell endpoint =
    # Ours vs INR WM false/vox (3-shell reference), BH within the fixel level of the ss1000 comparisons (Ours vs every
    # baseline x fixel metrics + matched-false weak recall vs INR); each reference is its own family.
    ones = [S for S in HO if load(S, "ss1000", "r2b_ss") or load(S, "ss1000", "inr_msmtcsd_ss")]
    put("nOneN", str(len(ones)), "held-out subjects with ss1000 results")
    for root, pre, rows_, where in (("results", "nOne", ONE_ROWS, "3-shell reference"),
                                    ("results_refb", "nOneRefOne", ONE_REF_ROWS, "b=1000 reference (ref_b1000)")):
        cells1, fam = {}, []
        for key in rows_:
            ours1 = values("ss1000", "r2b_ss", key, ones, root)
            for lab, run in ONE_M:
                v = values("ss1000", run, key, ones, root)
                cells1[(key, lab)] = v
                if lab not in ("Ours", "Learned") and LEVEL[key] == "fixel":
                    common = [S for S in v if S in ours1]
                    fam.append((key, lab, wil([ours1[S] for S in common], [v[S] for S in common]) if len(common) >= MIN_TEST_N else None, len(common)))
        wm = []
        for S in ones:
            a, b = load(S, "ss1000", "r2b_ss", root=root), load(S, "ss1000", "inr_msmtcsd_ss", root=root)
            sa, sb = g(a, "sweep", "refit_f2f"), g(b, "sweep", "refit_f2f")
            if sa and sb:
                k = list(sb["fmls_peak_value"]).index(0.1)
                wm.append((sweep_at(sa, sb["wm_false"][k]), sb["lobe2_rec_weak"][k]))
        fam.append(("WeakMatched", "INR", wil(*zip(*wm)) if len(wm) >= MIN_TEST_N else None, len(wm)))
        area1 = {lab: {S: v for S in ones if (v := one_area(g(load(S, "ss1000", run, root=root), "sweep", "refit_f2f"), ONE_BAND[root])) is not None}
                 for lab, run in ONE_AREA_M}
        area_d = {}
        for lab in ("INR", "MSMT"):
            common = [S for S in ones if S in area1["Ours"] and S in area1[lab]]
            area_d[lab] = [area1["Ours"][S] - area1[lab][S] for S in common]
            fam.append(("AreaAll", lab, wil([area1["Ours"][S] for S in common], [area1[lab][S] for S in common]) if len(common) >= MIN_TEST_N else None, len(common)))
        DUMP[pre + "|AreaAll"] = area1
        DUMP[pre] = {f"{lab}|{key}": v for (key, lab), v in cells1.items()}
        DUMP[pre + "|WeakMatched"] = [list(t) for t in wm]
        adj1 = {(k, lab): (h, n_) for (k, lab, _, n_), h in zip(fam, bh([t[2] for t in fam]))}
        for key in rows_:
            for lab, run in ONE_M:
                v = list(cells1[(key, lab)].values())
                h, n_ = adj1.get((key, lab), (None, 0))
                star = lab != "Ours" and h is not None and h < 0.05 and n_ >= MIN_TEST_N
                put(f"{pre}{lab}{key}", fmt_ms(v, MET[key][1]) + ("\\nsig{}" if star else ""), f"ss1000 vs {where}, row {key}, column {lab} (n={len(v)})")
        h, n_ = adj1.get(("False", "INR"), (None, 0))
        put(f"{pre}FalseP", fmt_p(h, n_), f"ss1000 vs {where}: Ours vs INR WM false/vox, BH q within the ss1000 fixel level")
        fo, fi = cells1.get(("False", "Ours"), {}), cells1.get(("False", "INR"), {})
        cf = [S for S in fo if S in fi]
        put(f"{pre}FalseFewerCount", str(sum(fo[S] < fi[S] for S in cf)), f"ss1000 vs {where}: subjects where ours has fewer false fixels than INR")
        put(f"{pre}FalseFewerN", str(len(cf)), f"ss1000 vs {where}: subjects with both values")
        put(f"{pre}WeakMatchedOurs", fmt_ms([x for x, _ in wm], "{:.3f}"), f"ss1000 vs {where}: Ours weak recall at INR's false/vox")
        put(f"{pre}WeakMatchedINR", fmt_ms([y for _, y in wm], "{:.3f}"), f"ss1000 vs {where}: INR weak recall at threshold 0.1")
        put(f"{pre}WeakMatchedDiff", fmt_ms([x - y for x, y in wm], "{:+.3f}"), f"ss1000 vs {where}: Ours - INR at matched false")
        put(f"{pre}WeakMatchedHigherCount", str(sum(x > y for x, y in wm)), f"ss1000 vs {where}: subjects where Ours matched weak recall > INR")
        put(f"{pre}WeakMatchedHigherN", str(len(wm)), f"ss1000 vs {where}: subjects with both sweeps")
        h, n_ = adj1.get(("WeakMatched", "INR"), (None, 0))
        put(f"{pre}WeakMatchedP", fmt_p(h, n_), f"ss1000 vs {where}: matched weak recall q, BH within the ss1000 fixel level")
        put(f"{pre}BandLow", f"{ONE_BAND[root][0]:.2f}", f"ss1000 vs {where}: frontier band lower edge (false fixels / WM voxel)")
        put(f"{pre}BandHigh", f"{ONE_BAND[root][1]:.2f}", f"ss1000 vs {where}: frontier band upper edge")
        for lab, _ in ONE_AREA_M:
            put(f"{pre}{lab}AreaAll", fmt_ms(list(area1[lab].values()), "{:.3f}"), f"ss1000 vs {where}: frontier area all weak, {lab} (n={len(area1[lab])})")
        for lab in ("INR", "MSMT"):
            d = area_d[lab]
            put(f"{pre}Area{lab}Diff", fmt_ms(d, "{:+.3f}"), f"ss1000 vs {where}: frontier area all weak, Ours - {lab}")
            put(f"{pre}Area{lab}HigherCount", str(sum(x > 0 for x in d)), f"ss1000 vs {where}: subjects where Ours area > {lab}")
            put(f"{pre}Area{lab}HigherN", str(len(d)), f"ss1000 vs {where}: subjects with both areas")
            h, n_ = adj1.get(("AreaAll", lab), (None, 0))
            put(f"{pre}Area{lab}P", fmt_p(h, n_), f"ss1000 vs {where}: frontier area Ours vs {lab} q, BH within the ss1000 family of this reference")
    # ---------------- SHOREPred (supervised baseline, released weights; macro label SP). Its training split contains
    # hcp_sub111312 and hcp_sub125525, so SP cells and Ours-vs-SP tests use the other held-out subjects only (SP_SUBJ).
    # Ours-vs-SP tests are their own BH family per setting and reference (fixel + fODF keys of the full row set), so the pre-declared
    # families above are unchanged. Cells: \n{Main,Full,One,OneRefOne}SP<Key> (+ * when BH q < 0.05, n >= MIN_TEST_N);
    # tests: \n<Grp>SP<Key>P; extrapolation from ss1000 to measured b=2000/3000: \nExtrap{Ours,SP}NRMSEb{Two,Three}.
    # Main and Full are the same sp6 setting, so Main's SP tests take their q from the Full family (one q per test).
    sp_subj = [S for S in HO if S not in SP_TRAIN]

    def sp_family(T, run_o, root, rows_, subs):
        fam = []
        for key in rows_:
            v, o = values(T, "shorepred", key, subs, root), values(T, run_o, key, subs, root)
            common = [S for S in v if S in o]
            if LEVEL[key] in ("fixel", "fodf"):
                fam.append((key, wil([o[S] for S in common], [v[S] for S in common]) if len(common) >= MIN_TEST_N else None, len(common)))
        return {k: (h, n_) for (k, _, n_), h in zip(fam, bh([t[1] for t in fam]))}

    for grp, T, run_o, root, rows_ in (("Main", "sp6", "r2b", "results", MAIN_ROWS), ("Full", "sp6", "r2b", "results", FULL_ROWS),
                                        ("One", "ss1000", "r2b_ss", "results", ONE_ROWS),
                                        ("OneRefOne", "ss1000", "r2b_ss", "results_refb", ONE_REF_ROWS)):
        subs = [S for S in sp_subj if load(S, T, "shorepred", root=root)]
        put(f"n{grp}SPN", str(len(subs)), f"SHOREPred {grp} ({T}, {root}): n subjects (training-set subjects excluded)")
        adjs = sp_family(T, run_o, root, FULL_ROWS if grp == "Main" else rows_, subs)
        for key in rows_:
            v = list(values(T, "shorepred", key, subs, root).values())
            h, n_ = adjs.get(key, (None, 0))
            star = h is not None and h < 0.05 and n_ >= MIN_TEST_N
            put(f"n{grp}SP{key}", fmt_ms(v, MET[key][1]) + ("\\nsig{}" if star else ""), f"SHOREPred {grp} ({T}), row {key} (n={len(v)})")
            if key in adjs:
                put(f"n{grp}SP{key}P", fmt_p(h, n_), f"Ours vs SHOREPred {grp} ({T}) {key}: Wilcoxon, BH q within the SP family")
    xs = {lab: {b: [] for b in (2000, 3000)} for lab in ("Ours", "SP")}
    for S in ["hcp_sub100610"]:   # dev subject only (user decision); Ours uses hcp_sub102816's WM response
        for lab, run in (("Ours", "x1000_r2b_ss"), ("SP", "x1000_shorepred")):
            m = load(S, "sp6", run, root="sweep/shorepred_x/results")
            for b in (2000, 3000):
                v = g(m, "signal", "per_shell", str(b), "nrmse_brain")
                if v is not None:
                    xs[lab][b].append(v)
    put("nExtrapN", str(len(xs["SP"][2000])), "shell extrapolation, dev subject hcp_sub100610 only (ss1000 input -> measured b=2000/3000 test volumes)")
    for lab in xs:
        for b, w in ((2000, "Two"), (3000, "Three")):
            put(f"nExtrap{lab}NRMSEb{w}", fmt_ms(xs[lab][b], "{:.3f}"), f"extrapolated b={b} NRMSE (brain), {lab}; Ours uses another subject's WM response")
    # ---------------- phantom: dropped from the paper (EXPERIMENTS_TRIED.md); macros only if INCLUDE_PHANTOM
    if INCLUDE_PHANTOM:
        PR = MP / "phantom/weak25/results"
        SNRW = {10: "Ten", 20: "", 30: "Thirty"}     # headline macros = SNR 20 (in vivo SNR); SNR 10 / 30 get a suffix
        # in vivo settings (weak25/results, refit readout) = headline names; Native = own-fODF readout (results/<M>_own);
        # Step = earlier step-matched protocol (weak25/results_stepmatched, refit readout), appendix
        PRS = MP / "phantom/weak25/results_stepmatched"
        VAR = [(lab, tag, PR, "") for lab, tag in (("Ours", "R2b"), ("INR", "INR"), ("MSMT", "MSMT_sp6"), ("NoLobe", "TW40"))]
        VAR += [(lab, tag, PR, "Native") for lab, tag in (("Ours", "R2b_own"), ("INR", "INR_own"), ("NoLobe", "TW40_own"), ("MSMT", "MSMT_sp6_own"))]
        VAR += [(lab, tag, PRS, "Step") for lab, tag in (("Ours", "R2b"), ("INR", "INR"), ("NoLobe", "TW40"), ("MSMT", "MSMT_sp6"))]
        VAR += [(lab, tag, PRS, "StepNative") for lab, tag in (("Ours", "R2b_own"), ("NoLobe", "TW40_own"))]
        for lab0, tag, root, vsfx in VAR:
            lab = lab0 + vsfx
            if vsfx and not (root / tag).exists():
                continue
            for snr, sfx in SNRW.items():
                a50, f60 = [], []
                # noise draw r0 only for every method (equal treatment); r1/r2 diagnostics are reported separately
                lo_hi = []                                 # datasets where 50% is never reached ("hi") or already at the first angle ("lo")
                for p in sorted((root / tag).glob(f"snr{snr}_r0.json")) if (root / tag).exists() else []:
                    d = json.loads(p.read_text())["per_angle"]
                    ang = sorted(int(k) for k in d)
                    sens = [d[str(a)]["crossing"]["sens"] for a in ang]
                    hit = [i for i in range(1, len(ang)) if sens[i - 1] < 0.5 <= sens[i]]
                    if sens[0] >= 0.5:
                        lo_hi.append(("lo", ang[0]))
                    elif hit:
                        i = hit[0]
                        a50.append(ang[i - 1] + (0.5 - sens[i - 1]) * (ang[i] - ang[i - 1]) / max(sens[i] - sens[i - 1], 1e-9))
                    else:
                        lo_hi.append(("hi", ang[-1]))
                    f60.append(float(np.mean([d[str(a)]["crossing"]["false_per_vox"] for a in ang if a > 60])))
                if sfx and not f60:
                    continue
                if lo_hi and not a50:
                    kind, a = lo_hi[0]
                    v50 = f"$>${a}" if kind == "hi" else f"$<${a}"
                else:
                    v50 = fmt_ms(a50, "{:.0f}")
                n_ph = len(f60)
                put(f"nPhantomSensFifty{lab}{sfx}", v50, f"results.tex l.8 50% sensitivity angle, {lab}, SNR {snr} (n datasets={n_ph}; '>90' = never reaches 50%, '<20' = already at 20 deg)")
                put(f"nPhantomFalseAboveSixty{lab}{sfx}", fmt_ms(f60, "{:.3f}"), f"results.tex l.9 false/vox above 60 deg, {lab}, SNR {snr} (n datasets={n_ph})")
                put(f"nPhantomN{lab}{sfx}", str(n_ph), f"noise draws behind the {lab} SNR {snr} phantom macros (r0 only)")
        nds = len(list((PR / "R2b").glob("snr20_r0.json"))) if (PR / "R2b").exists() else 0
        put("nPhantomDraws", str(nds), "noise draws per method in the phantom figure and macros (r0 only, every method; no SD band)")
        put("nPhantomSNR", "20", "experiments.tex l.19 '(SNR [XXX])' = the in vivo SNR; headline phantom numbers")
        have = sorted({int(p.stem[3:].split("_")[0]) for p in (PR / "R2b").glob("snr*_r*.json")}) if (PR / "R2b").exists() else []
        put("nPhantomSNRAll", ", ".join(map(str, have[:-1])) + (" and " if len(have) > 1 else "") + (str(have[-1]) if have else "--"),
            "SNR levels with all methods (Fig 3 columns)")
    # ---------------- appendix tab:ablation rows from the rescored dev runs (seed mean; Dice: seeds with tracking)
    DEV = "hcp_sub100610"
    # Phase 2 has no dev-subject runs. appendix tab:ablation is labelled "earlier preprocessing without topup", so its
    # values are carried over verbatim from the paper's numbers.tex of 2026-12-05 (dev runs); bundle Dice
    # stays pending (no tractography number is carried over).
    DEV_CARRY = {"Ours": {"ACC": "0.713", "Fone": "0.655", "False": "0.401", "RecAll": "0.290", "RecWeak": "0.225", "Seeds": "3"},
                 "NoLobe": {"ACC": "0.707", "Fone": "0.650", "False": "0.453", "RecAll": "0.303", "RecWeak": "0.233", "Seeds": "3"},
                 "INR": {"ACC": "0.697", "Fone": "0.650", "False": "0.511", "RecAll": "0.317", "RecWeak": "0.235", "Seeds": "2"}}
    for lab, runs in (("Ours", ["r2b", "r2b_s1", "r2b_s2"]), ("NoLobe", ["tw40", "tw40_s1", "tw40_s2"]),
                      ("INR", ["inr_msmtcsd", "inr_msmtcsd_s1"])):
        ms = [m for m in (load(DEV, "sp6", r) for r in runs) if m]
        ts = [t for t in (load(DEV, "sp6", r, "tracto") for r in runs) if t and g(t, "mean", "all_dice") is not None]
        for key, f, get in (("ACC", "{:.3f}", lambda m: g(m, "summary", "acc")), ("Fone", "{:.3f}", lambda m: g(m, "summary", "f1")),
                            ("False", "{:.3f}", lambda m: g(m, "summary", "wm_false")),
                            ("RecAll", "{:.3f}", lambda m: f2f01(m, "lobe2_rec")),
                            ("RecWeak", "{:.3f}", lambda m: f2f01(m, "lobe2_rec_weak"))):
            v = [get(m) for m in ms if get(m) is not None]
            put(f"nAbl{lab}{key}", f.format(float(np.mean(v))) if v else DEV_CARRY[lab][key],
                f"appendix tab:ablation {lab} {key}, dev seed mean (n={len(v)})" + ("" if v else " [carried over: dev subject, pre-topup, paper numbers.tex 2026-12-05]"))
        put(f"nAbl{lab}Seeds", str(len(ms)) if ms else DEV_CARRY[lab]["Seeds"], f"appendix tab:ablation {lab} seeds" + ("" if ms else " [carried over]"))
        v = [t["mean"]["all_dice"] for t in ts]
        put(f"nAbl{lab}Dice", f"{np.mean(v):.3f}" if v else "--", f"appendix tab:ablation {lab} bundle Dice (n={len(v)} tracked seeds)")
    # ---------------- fixed-diffusivity ablation (a2_fixiso = A2 with the fixed Dhollander GM/CSF responses of INR-MSMT-CSD
    # in place of the learned D1, D2); phase2/results/ablation_fixiso_n10.json (per-subject values, scored by score_p2.py).
    # Own family: BH over 14 tests = 7 endpoints x {(a) A2 vs fixiso, (b) fixiso vs INR-MSMT-CSD}; exact paired Wilcoxon.
    fx_path = Path(os.environ["MIDL_FIXISO"])
    if fx_path.exists():
        fx = json.loads(fx_path.read_text())
        ps_ = fx["per_subject"]
        keys = ["AreaFullAll", "AreaConsMid", "False", "ACCzero", "NRMSEb1000", "NRMSEb2000", "NRMSEb3000"]
        fmtk = {k: ("{:.4f}" if k.startswith("NRMSE") else "{:.3f}") for k in keys}
        nm_ = {"NRMSEb1000": "NRMSEbOne", "NRMSEb2000": "NRMSEbTwo", "NRMSEb3000": "NRMSEbThree"}   # macro names: letters only
        hib_ = {"AreaFullAll": True, "AreaConsMid": True, "False": False, "ACCzero": True,
                "NRMSEb1000": False, "NRMSEb2000": False, "NRMSEb3000": False}
        subs_ = [S for S in fx["subjects"] if all(S in ps_[a][k] for a in ps_ for k in keys)] if isinstance(fx["subjects"], list) else sorted(ps_["A2"]["AreaFullAll"])
        tests_, pv_ = [], []
        for comp, A, B in (("A", "A2", "A2-fixiso"), ("B", "A2-fixiso", "INR-MSMT-CSD")):
            for k in keys:
                x = [ps_[A][k][S] for S in subs_]
                y = [ps_[B][k][S] for S in subs_]
                tests_.append((comp, k, x, y))
                pv_.append(wil(x, y))
        qv_ = bh(pv_)
        put("nFixIsoN", str(len(subs_)), "fixed-diffusivity ablation: subjects")
        for k in keys:
            put(f"nFixIso{nm_.get(k, k)}", fmt_ms([ps_["A2-fixiso"][k][S] for S in subs_], fmtk[k]), f"fixed-diffusivity arm (a2_fixiso), {k}")
            put(f"nFixIsoOurs{nm_.get(k, k)}", fmt_ms([ps_["A2"][k][S] for S in subs_], fmtk[k]), f"fixed-diffusivity table: A2 (same source), {k}")
            put(f"nFixIsoINR{nm_.get(k, k)}", fmt_ms([ps_["INR-MSMT-CSD"][k][S] for S in subs_], fmtk[k]), f"fixed-diffusivity table: INR-MSMT-CSD (same source), {k}")
        for (comp, k, x, y), q in zip(tests_, qv_):
            d = [a - b for a, b in zip(x, y)]
            what = "A2 minus fixiso" if comp == "A" else "fixiso minus INR-MSMT-CSD"
            put(f"nFixIso{comp}{nm_.get(k, k)}Diff", fmt_ms(d, fmtk[k].replace("{:", "{:+")), f"fixed-diffusivity ablation: {what}, {k}")
            put(f"nFixIso{comp}{nm_.get(k, k)}Higher", str(sum(a > b for a, b in zip(x, y))), f"fixed-diffusivity ablation: {what}, {k}: subjects where the first is higher (of {len(d)})")
            put(f"nFixIso{comp}{nm_.get(k, k)}Q", fmt_p(q, len(d)), f"fixed-diffusivity ablation: {what}, {k}: BH q over the 14 tests of this family")
        # >=60 deg frontier area (full ref.), A2 minus fixiso: descriptive only (Fig. ablation table), not in the 14-test BH family
        wa = {S: a2_area(c["full"], "weak >=60") for S in subs_ if (c := a2_curves(S, "a2")) is not None}
        wf = {S: a2_area(c["full"], "weak >=60") for S in subs_ if (c := a2_curves(S, "a2_fixiso")) is not None}
        sw_ = [S for S in subs_ if wa.get(S) is not None and wf.get(S) is not None]
        if sw_:
            dw = [wa[S] - wf[S] for S in sw_]
            put("nFixIsoAAreaFullWideDiff", fmt_ms(dw, "{:+.3f}"), f"fixed-diffusivity ablation: A2 minus fixiso, >=60 deg frontier area, full ref. (n={len(dw)}; descriptive, no test)")
            put("nFixIsoAAreaFullWideHigher", str(sum(d > 0 for d in dw)), f"fixed-diffusivity ablation: A2 minus fixiso, >=60 deg area: subjects where A2 is higher (of {len(dw)})")
        dv = fx.get("diffusivities", {})
        dfast = [v["a2_D_fast"] for v in dv.values() if "a2_D_fast" in v]
        dslow = [v["a2_D_slow"] for v in dv.values() if "a2_D_slow" in v]
        put("nFixIsoDfast", f"{1e3 * np.mean(dfast):.2f}" if dfast else "--", "A2 learned fast diffusivity D1, mean over subjects, 10^-3 mm^2/s")
        put("nFixIsoDslow", f"{1e3 * np.mean(dslow):.2f}" if dslow else "--", "A2 learned slow diffusivity D2, mean over subjects, 10^-3 mm^2/s")
    # ---------------- data / track / compute
    put("nDataRefVolumes", "193", "experiments.tex l.8 '[XXX] diffusion volumes' (dir96 + dir97)")
    put("nTrackRepeats", "--", "tracking repeats: pending (phase-2 final protocol = one tractogram per fODF)")
    put("nComputeOursMinutes", "26", "experiments.tex l.39 fit time (25.6 min solo, GB10, CUDA-graph lobe layer) -- replace '3--4 h on a shared'")
    put("nComputeLobeFactor", "about 2$\\times$", "appendix.tex l.10 'adds [XXX]' (R2b 25.6 min vs TW40 ~12 min per 40 epochs)")
    # ---------------- q of the sp6 secondary comparisons the running text calls (not) significant; same BH families as
    # the table stars (\n<Grp><Lab><Key>P holds the BH q, as the SHOREPred P macros do)
    for key, lab, where in (("RecWeak", "INR", "results.tex l.28 'not significant' (raw weak recall, Ours vs INR)"),
                            ("RecWeak", "NoLobe", "results.tex l.30 'both q<0.05' (weak recall, Ours vs no-lobe)"),
                            ("RecAll", "NoLobe", "results.tex l.30 'both q<0.05' (all-crossing recall, Ours vs no-lobe)"),
                            ("RecAll", "INR", "results.tex l.30 'q<0.05' (all-crossing recall, Ours vs INR)"),
                            ("DiceAll", "NoLobe", "results.tex l.67 'slightly higher than Ours, q<0.05' (bundle Dice, Ours vs no-lobe)")):
        put(f"nFull{lab}{key}P", fmt_p(sec_p(key, lab), sec_n(key, lab)), f"{where}; BH q within the {LEVEL[key]} level")
    sig_hi, sig_lo = [], []
    if bt.exists():
        for r in rows:
            if r.get("q") is not None and r["q"] < 0.05:
                (sig_hi if r["diff"] > 0 else sig_lo).append(r["bundle"])
    put("nTrackBundlesSigOursHigher", str(len(sig_hi)) if bt.exists() else "--",
        "results.tex l.67 'nine favored Ours'; appendix.tex l.317 'nine in favor of': bundles with q < 0.05 and mean Ours Dice > INR")
    put("nTrackBundlesSigINRHigher", str(len(sig_lo)) if bt.exists() else "--",
        "appendix.tex l.317 'one in favor of INR-MSMT-CSD': bundles with q < 0.05 and mean INR Dice > Ours")
    bundle_cmt = [f"% bundles with BH q < 0.05, Ours higher: {', '.join(sig_hi) or 'none'}; INR higher: {', '.join(sig_lo) or 'none'}"]
    # ---------------- A2 (LobeINR + learned per-shell noise)
    a2_subs, a2_tbd = a2_macros(put)
    # ---------------- LA5c clinical cohort
    la_math, la_cmt = la5c_macros(put)
    # ---------------- Appendix J direction-count sweep
    protocol_macros(put)
    # ---------------- write
    out = args.out
    assert out.resolve() != (MP / "results").resolve(), "refusing to write into the results tree"
    out.mkdir(parents=True, exist_ok=True)
    n_nodf = len([S for S in included if S in NODF_SUBJ("sp6")])
    hdr = [f"% numbers.tex generated {time.strftime('%F %T')} by stats/make_numbers.py -- do not edit",
           f"% held-out subjects included (sp6, n={n}): {', '.join(included) or 'none'}",
           f"% single-shell subjects included (n={len(singles)}): {', '.join(singles) or 'none'}",
           f"% single-shell b=1000 (ss1000) subjects included (n={len(ones)}): {', '.join(ones) or 'none'}",
           f"% A2 (LobeINR + learned per-shell noise; \\nE..., \\nLsn..., \\nAbl[Learned|Fixed|LL|Noise]..., \\nSigma/Weight/Share...) subjects (sp6, n={len(a2_subs)}): {', '.join(a2_subs) or 'none'}; band {A2_BAND[0]:.2f}-{A2_BAND[1]:.2f}; E1-E3 Holm over the three; secondary BH within level (SHOREPred own family); ablation its own BH family; {len(a2_tbd)} macros are \\textbf{{[TBD]}} (not scored for A2)",
           f"% values: mean $\\pm$ SD over subjects (seed 0; NODF: n={n_nodf} subjects, SHOREPred: training subjects excluded); p-values (paired two-sided exact Wilcoxon signed-rank) only for n >= 7; primary E1-E3 (A2): Holm over the three; secondary (incl. the former R2b P1/P2): Benjamini-Hochberg q within each family (evaluation level; 2x2 ablation; ss1000 per reference; bundles; SHOREPred), secondary p macros hold q; * = q < 0.05 vs ours (A2 E1-E3 cells: primary Holm p)",
           f"% PHASE 2 (hcp_topup): MIDL_MP={MP}; tractography: final protocol (tracto_final.json; Dice, FBC %, bundles A2 vs INR-MSMT-CSD; A2 vs A2-LL tract tests: own BH family of 3); dev-subject (hcp_sub100610), ss3000, seed and extrapolation runs were not re-run (their macros are --)",
           f"% Wilcoxon tests that fell back from the exact null (zero or tied |d|): {len(WIL_NONEXACT)} {WIL_NONEXACT[:10]}"]
    import re as _re
    pre = {"nTrackBundlesSigOursHigher": bundle_cmt, "nLAN": la_cmt}
    body = []
    for k, v in macros.items():
        body += pre.get(k, [])
        # text-mode values get a $-$ minus; math-mode values (LA5c p/q/d) are written as they are
        body.append(f"\\newcommand{{\\{k}}}{{{v if k in la_math else _re.sub(r'(?<![\\w$-])-(?=[0-9.])', '$-$', v)}}}")
    (out / "numbers.tex").write_text("\n".join(hdr + body) + "\n")
    DUMP["r2b_cells"] = {f"{lab}|{key}": v for (key, lab), v in cells.items()}
    (out / "per_subject.json").write_text(json.dumps(DUMP, indent=0))
    md = ["# numbers.tex macro map", "", f"Generated {time.strftime('%F %T')}. Paper source: `{PAPER}/*.tex`; replace each `\\xx{{tag}}`",
          "at the location with the macro. Held-out included: " + (", ".join(included) or "none") + ".", "",
          "| macro | current value | paper location |", "|---|---|---|"]
    md += [f"| `\\{k}` | {v.replace('|', '/')} | {w} |" for k, v, w in mp]
    (out / "numbers_map.md").write_text("\n".join(md) + "\n")
    print(f"numbers.tex: {len(macros)} macros, held-out n={n}, single n={len(singles)}")


if __name__ == "__main__":
    main()
