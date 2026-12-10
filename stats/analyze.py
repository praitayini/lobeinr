"""Pre-registered analysis (RESULTS.md sections 4-6): frontier areas, E1-E4, secondary tests, claim rule, sigmas.
Usage: analyze.py [S1|S2|all] [--subjects a,b,...]  -> results/analysis_<setting>.json, results/tables_<setting>.md
Only subjects whose A2 run is scored are used (n printed); p-values are only meaningful at n = 10.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

H = Path(os.environ["HELDOUT_ROOT"])
MINE = H / "root/midl_paper/results"
MINE_B = H / "refb/mp/results"
PAPER = H / "data/paper/results"
PAPER_B = H / "data/paper/results_refb"
CONS = Path(os.environ["CONS_ROOT"]) / "results/per_subject"
SUBJ = ["hcp_sub102816", "hcp_sub104416", "hcp_sub105923", "hcp_sub111312", "hcp_sub130114", "hcp_sub115825",
        "hcp_sub125525", "hcp_sub115017", "hcp_sub111514", "hcp_sub114823"]
THR = [0.02, 0.04, 0.06, 0.08, 0.1, 0.12, 0.15, 0.2, 0.25, 0.3, 0.4]
BAND = {("S1", "full"): (0.30, 0.55), ("S1", "cons"): (0.30, 0.55), ("S2", "full"): (0.60, 1.10), ("S2", "b1000"): (0.55, 0.95)}
METHODS = {"S1": {"A2": ("mine", "a2"), "A2-LL": ("mine", "a2ll"), "LobeINR": ("paper", "r2b"), "-LL": ("paper", "tw40"),
                  "INR-MSMT-CSD": ("paper", "inr_msmtcsd"), "MSMT-CSD": ("paper", "msmt_csd"), "NeSH": ("paper", "nesh"),
                  "NODF": ("paper", "nodf"), "SHOREPred": ("paper", "shorepred")},
           "S2": {"A2": ("mine", "a2"), "A2-LL": ("mine", "a2ll"), "LobeINR": ("paper", "r2b_ss"), "-LL": ("paper", "tw40_ss"),
                  "INR-MSMT-CSD": ("paper", "inr_msmtcsd_ss"), "MSMT-CSD": ("paper", "msmt_csd"), "NeSH": ("paper", "nesh"),
                  "NODF": ("paper", "nodf"), "SHOREPred": ("paper", "shorepred")}}
TSET = {"S1": "sp6", "S2": "ss1000"}
CLASSES = ("weak all", "weak 45-60", "weak >=60")


def jl(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def g(d, *ks):
    for k in ks:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def curves(setting: str, S: str, kind: str, run: str) -> dict | None:
    """{ref: {"x": [...], cls: [...]}} with ref in full / cons (S1) or full / b1000 (S2), on the 11 paper thresholds."""
    T = TSET[setting]
    out = {}
    if kind == "mine":
        m = jl(MINE / S / T / run / "metrics.json")
        if not g(m, "sweep", "refit_f2f"):
            return None
        sw = m["sweep"]["refit_f2f"]
        assert list(sw["fmls_peak_value"]) == THR
        out["full"] = {"x": sw["wm_false"], "weak all": sw["lobe2_rec_weak"],
                       **{c: sw.get(f"orig {c}") for c in CLASSES[1:]}}
        if setting == "S1" and f"cons weak all" in sw:
            out["cons"] = {"x": sw["wm_false"], **{c: sw[f"cons {c}"] for c in CLASSES}}
        if setting == "S2":
            mb = jl(MINE_B / S / T / run / "metrics.json")
            if g(mb, "sweep", "refit_f2f"):
                b = mb["sweep"]["refit_f2f"]
                out["b1000"] = {"x": b["wm_false"], "weak all": b["lobe2_rec_weak"],
                                **{c: b.get(f"orig {c}") for c in CLASSES[1:]}}
        return out
    m = jl(PAPER / S / T / run / "metrics.json")
    if not g(m, "sweep", "refit_f2f"):
        return None
    sw = m["sweep"]["refit_f2f"]
    assert list(sw["fmls_peak_value"]) == THR
    out["full"] = {"x": sw["wm_false"], "weak all": sw["lobe2_rec_weak"], "weak 45-60": None, "weak >=60": None}
    if setting == "S1":
        c = jl(CONS / S / f"sweep_{run}.json")
        if c:
            pts = c["points"]
            assert [p["thr"] for p in pts] == THR
            assert max(abs(p["wm_false"] - a) for p, a in zip(pts, sw["wm_false"])) < 1e-9
            out["full"].update({"weak 45-60": [p["orig weak 45-60"] for p in pts], "weak >=60": [p["orig weak >=60"] for p in pts]})
            out["cons"] = {"x": sw["wm_false"], "weak all": [p["cons all weak"] for p in pts],
                           "weak 45-60": [p["cons weak 45-60"] for p in pts], "weak >=60": [p["cons weak >=60"] for p in pts]}
    else:
        b = g(jl(PAPER_B / S / T / run / "metrics.json"), "sweep", "refit_f2f")
        if b:
            out["b1000"] = {"x": b["wm_false"], "weak all": b["lobe2_rec_weak"], "weak 45-60": None, "weak >=60": None}
    return out


def interp(c: dict, cls: str, x0):
    x, y = np.asarray(c["x"], float), np.asarray(c[cls], float)
    o = np.argsort(x)
    return np.interp(x0, x[o], y[o])


def covered(c: dict, band) -> bool:
    return min(c["x"]) <= band[0] and max(c["x"]) >= band[1]


def area(c: dict, cls: str, band) -> float | None:
    if c is None or c.get(cls) is None:
        return None
    xs = np.linspace(band[0], band[1], 501)
    return float(np.trapezoid(interp(c, cls, xs), xs) / (band[1] - band[0]))


def at_x(c, cls, x0):
    if c is None or c.get(cls) is None:
        return None
    x = np.asarray(c["x"], float)
    if not (x.min() <= x0 <= x.max()):
        return None
    return float(interp(c, cls, x0))


def x_at_recall(c, cls, y0):
    """False rate where the curve reaches recall y0 (both monotone in the threshold)."""
    x, y = np.asarray(c["x"], float), np.asarray(c[cls], float)
    o = np.argsort(y)
    if not (y.min() <= y0 <= y.max()):
        return None
    return float(np.interp(y0, y[o], x[o]))


def wil(x, y):
    """midl_paper stats/make_numbers.py wil(): exact when no zero / tied |d|, else scipy default; two-sided."""
    d = np.array(x) - np.array(y)
    if len(d) < 2 or not np.any(d != 0):
        return None, None
    a = np.abs(d[d != 0])
    method = "exact" if len(a) == len(d) and len(np.unique(a)) == len(a) else "auto"
    try:
        return float(wilcoxon(x, y, method=method).pvalue), method
    except ValueError:
        return None, None


def holm(ps):
    idx = [i for i, p in enumerate(ps) if p is not None]
    out, run = [None] * len(ps), 0.0
    for r, i in enumerate(sorted(idx, key=lambda i: ps[i])):
        run = max(run, min(1.0, (len(idx) - r) * ps[i]))
        out[i] = run
    return out


def bh(ps):
    idx = [i for i, p in enumerate(ps) if p is not None and not math.isnan(p)]
    out = [None] * len(ps)
    if not idx:
        return out
    m = len(idx)
    order = sorted(idx, key=lambda i: ps[i])
    q, prev = {}, 1.0
    for r in range(m, 0, -1):
        i = order[r - 1]
        prev = min(prev, ps[i] * m / r)
        q[i] = min(prev, 1.0)
    for i in idx:
        out[i] = q[i]
    return out


def scalars(setting, S, kind, run) -> dict:
    T = TSET[setting]
    if kind == "mine":
        m = jl(MINE / S / T / run / "metrics.json") or {}
        nr = {b: g(m, "nrmse", "per_shell", b, "nrmse_brain") for b in ("1000", "2000", "3000")}
        lsn = m.get("lsn")
        mb = jl(MINE_B / S / T / run / "metrics.json") or {}
    else:
        m = jl(PAPER / S / T / run / "metrics.json") or {}
        nr = {b: g(m, "summary", f"nrmse_b{b}") for b in ("1000", "2000", "3000")}
        lsn = None
        mb = jl(PAPER_B / S / T / run / "metrics.json") or {}
    return {"default_false": g(m, "fixel", "wm", "method_false_fixels_per_vox"), "f1": g(m, "fixel", "wm", "fixel_f1"),
            "acc_l0": g(m, "fodf", "acc_l0"), "acc_l1": g(m, "fodf", "acc"), **{f"nrmse_b{b}": v for b, v in nr.items()},
            "b1000_default_false": g(mb, "fixel", "wm", "method_false_fixels_per_vox"), "b1000_f1": g(mb, "fixel", "wm", "fixel_f1"),
            "lsn": lsn}


def claim_points(ca, cb, band):
    pts = {band[0], band[1]} | {x for x in list(ca["x"]) + list(cb["x"]) if band[0] <= x <= band[1]}
    return sorted(pts)


def analyse(setting: str, subjects: list[str]) -> dict:
    meth = METHODS[setting]
    refs = ("full", "cons") if setting == "S1" else ("full", "b1000")
    data = {}
    for S in subjects:
        a2 = curves(setting, S, "mine", "a2")
        if a2 is None:
            continue
        data[S] = {k: {"curves": curves(setting, S, kind, run), "scal": scalars(setting, S, kind, run)}
                   for k, (kind, run) in meth.items()}
    subs = list(data)
    per = {}   # per[S][method][metric] = value
    flags = []
    for S in subs:
        per[S] = {}
        inr_def = g(data[S], "INR-MSMT-CSD", "scal", "default_false")
        a2ll_c = g(data[S], "A2-LL", "curves")
        a2ll_rec = None
        if a2ll_c:
            a2ll_rec = at_x(a2ll_c["full"], "weak all", g(data[S], "A2-LL", "scal", "default_false"))
        for k in meth:
            c, sc = data[S][k]["curves"], data[S][k]["scal"]
            if c is None:
                continue
            v = {kk: vv for kk, vv in sc.items() if kk != "lsn"}
            for ref in refs:
                if ref not in c:
                    continue
                band = BAND[(setting, ref)]
                if not covered(c[ref], band):
                    flags.append((S, k, ref, [round(min(c[ref]["x"]), 3), round(max(c[ref]["x"]), 3)]))
                for cls in CLASSES:
                    v[f"area {ref} {cls}"] = area(c[ref], cls, band)
                    if setting == "S1":
                        v[f"rec@0.40 {ref} {cls}"] = at_x(c[ref], cls, 0.40)
                    if inr_def is not None:
                        v[f"rec@INRdefault {ref} {cls}"] = at_x(c[ref], cls, inr_def)
                    v[f"rec@0.1 {ref} {cls}"] = c[ref][cls][THR.index(0.1)] if c[ref].get(cls) is not None else None
            if a2ll_rec is not None:
                v["false@A2-LLrecall"] = x_at_recall(c["full"], "weak all", a2ll_rec)
            per[S][k] = v
    # claim rule (b): pointwise A2 >= INR-MSMT-CSD inside the band
    claim = {}
    if setting == "S1":
        for ref, cls in (("full", "weak all"), ("cons", "weak 45-60")):
            band = BAND[(setting, ref)]
            ok = {}
            for S in subs:
                ca, cb = data[S]["A2"]["curves"].get(ref), (data[S]["INR-MSMT-CSD"]["curves"] or {}).get(ref)
                if ca is None or cb is None:
                    continue
                xs = claim_points(ca, cb, band)
                d = interp(ca, cls, xs) - interp(cb, cls, xs)
                ok[S] = {"all_at_or_above": bool((d >= 0).all()), "min_diff": float(d.min()), "n_points": len(xs)}
            claim[f"{ref} {cls}"] = {"per_subject": ok, "n_ok": sum(v["all_at_or_above"] for v in ok.values()), "n": len(ok)}
    # tests
    def test(a, b, metric):
        xs = [(per[S].get(a, {}).get(metric), per[S].get(b, {}).get(metric)) for S in subs]
        xs = [(x, y) for x, y in xs if x is not None and y is not None]
        if len(xs) < 2:
            return {"a": a, "b": b, "metric": metric, "n": len(xs), "p": None}
        x, y = np.array([u for u, _ in xs]), np.array([w for _, w in xs])
        p, how = wil(x, y)
        return {"a": a, "b": b, "metric": metric, "n": len(xs), "mean_a": float(x.mean()), "sd_a": float(x.std(ddof=1)),
                "mean_b": float(y.mean()), "sd_b": float(y.std(ddof=1)), "diff": float((x - y).mean()),
                "diff_sd": float((x - y).std(ddof=1)), "n_a_greater": int((x > y).sum()), "n_a_less": int((x < y).sum()),
                "p": p, "method": how}
    res = {"setting": setting, "subjects": subs, "n": len(subs), "bands": {f"{k[1]}": v for k, v in BAND.items() if k[0] == setting},
           "not_covered": flags, "per_subject": per, "claim_pointwise": claim}
    if setting == "S1":
        prim = [test("A2", "INR-MSMT-CSD", "area full weak all"), test("A2", "INR-MSMT-CSD", "area cons weak 45-60"),
                test("A2", "LobeINR", "area full weak all")]
        for t, ph in zip(prim, holm([t["p"] for t in prim])):
            t["p_holm"] = ph
        res["primary"] = dict(zip(("E1", "E2", "E3"), prim))
        sec_metrics = ([f"area {r} {c}" for r in refs for c in CLASSES] + [f"rec@0.40 {r} {c}" for r in refs for c in CLASSES]
                       + [f"rec@INRdefault {r} {c}" for r in refs for c in CLASSES]
                       + ["default_false", "f1", "acc_l0", "acc_l1", "nrmse_b1000", "nrmse_b2000", "nrmse_b3000"])
        prim_keys = {("INR-MSMT-CSD", "area full weak all"), ("INR-MSMT-CSD", "area cons weak 45-60"), ("LobeINR", "area full weak all")}
        sec = []
        for b in meth:
            if b == "A2":
                continue
            for mt in sec_metrics + (["false@A2-LLrecall"] if b == "A2-LL" else []):
                if (b, mt) in prim_keys:
                    continue
                if b in ("MSMT-CSD", "NeSH", "NODF", "SHOREPred") and mt.startswith(("area", "rec@0.40", "rec@INR")):
                    ref = mt.split()[1]
                    if any(f[1] == b and f[2] == ref for f in flags):
                        sec.append({"a": "A2", "b": b, "metric": mt, "p": None, "note": "sweep does not span the band"})
                        continue
                sec.append(test("A2", b, mt))
        for t, q in zip(sec, bh([t.get("p") for t in sec])):
            t["q_bh"] = q
        res["secondary"] = sec
        e1, e2 = res["primary"]["E1"], res["primary"]["E2"]
        a_ok = all(e.get("p_holm") is not None and e["p_holm"] < 0.05 and e["diff"] > 0 for e in (e1, e2))
        b_ok = all(v["n_ok"] >= 8 for v in claim.values()) if claim else False
        res["claim_rule"] = {"a_E1_E2_significant_favour_A2": a_ok, "b_pointwise_8of10_both_curves": b_ok,
                             "headline_holds": a_ok and b_ok and len(subs) == 10}
    else:
        metrics = ([f"area {r} weak all" for r in refs] + [f"rec@INRdefault {r} weak all" for r in refs] + [f"rec@0.1 {r} weak all" for r in refs]
                   + ["default_false", "b1000_default_false", "f1", "b1000_f1", "acc_l0", "acc_l1", "nrmse_b1000"])
        sec = []
        for b in meth:
            if b == "A2":
                continue
            for mt in metrics + (["false@A2-LLrecall"] if b == "A2-LL" else []):
                sec.append(test("A2", b, mt))
        for t, q in zip(sec, bh([t.get("p") for t in sec])):
            t["q_bh"] = q
        res["secondary"] = sec
    # learned noise
    res["lsn"] = {S: {k: data[S][k]["scal"]["lsn"] for k in ("A2", "A2-LL") if data[S].get(k) and data[S][k]["scal"]["lsn"]} for S in subs}
    return res


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    subs = SUBJ
    if "--subjects" in sys.argv:
        subs = sys.argv[sys.argv.index("--subjects") + 1].split(",")
    (H / "results").mkdir(exist_ok=True)
    for st in (("S1", "S2") if which == "all" else (which,)):
        r = analyse(st, subs)
        (H / f"results/analysis_{st}.json").write_text(json.dumps(r, indent=1))
        print(st, "n =", r["n"], "not covered:", r["not_covered"])
        if "primary" in r:
            for k, t in r["primary"].items():
                print(k, t["metric"], f"A2 {t.get('mean_a', float('nan')):.4f} vs {t['b']} {t.get('mean_b', float('nan')):.4f} "
                      f"diff {t.get('diff', float('nan')):+.4f} ({t.get('n_a_greater')}/{t['n']}) p {t['p']} holm {t.get('p_holm')}")
            print("claim", r["claim_rule"], {k: (v["n_ok"], v["n"]) for k, v in r["claim_pointwise"].items()})
