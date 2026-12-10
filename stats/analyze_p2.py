"""Per-subject tables of the phase-2 re-run (topup data) next to the old (no-topup) values.

Frontier area = stats/analyze.py area() (pre-specified: mean weak recall over the false-fixel band by linear
interpolation of the 11-threshold sweep, trapezoid on 501 points; curve held flat outside its range); bands unchanged:
sp6 0.30-0.55 (full and consensus reference), ss1000 0.60-1.10 (3-shell ref) and 0.55-0.95 (b=1000 ref).
Old values: paper metrics.json / consensus sweeps / b1000 results through heldout_lsn analyze.curves() and scalars()
(imported read-only), heldout_lsn A2 / A2-LL runs, paper tracto.json (phase2/old_ref/paper_tracto).
Usage: analyze_p2.py [S ...]  -> phase2/results/<S>.json + <S>.md, phase2/results/all_subjects.json
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze as A  # noqa: E402

MP = Path(os.environ["MP"])
P = MP / "phase2"
REFB = MP / "eval/refb/fake/mp/results"
OLD_TR = P / "old_ref/paper_tracto"
SUBJ = A.SUBJ
THR = A.THR
CLS = ("weak all", "weak 45-60", "weak >=60")
SP6 = [("A2 (LobeINR learned)", "a2", ("mine", "a2")), ("A2-LL", "a2ll", ("mine", "a2ll")),
       ("LobeINR fixed (r2b)", "r2b", ("paper", "r2b")), ("-LL (tw40)", "tw40", ("paper", "tw40")),
       ("INR-MSMT-CSD", "inr_msmtcsd", ("paper", "inr_msmtcsd")), ("MSMT-CSD lmax8 (old: lmax4)", "msmt_csd", ("paper", "msmt_csd")),
       ("MSMT-CSD lmax4 (old: lmax4)", "msmt_csd_l4", ("paper", "msmt_csd")), ("NeSH", "nesh", ("paper", "nesh")),
       ("NODF", "nodf", ("paper", "nodf")), ("SHOREPred", "shorepred", ("paper", "shorepred"))]
SS = [("LobeINR fixed (r2b_ss)", "r2b_ss", ("paper", "r2b_ss")), ("A2", "a2", ("mine", "a2")), ("A2-LL", "a2ll", ("mine", "a2ll")),
      ("-LL (tw40_ss)", "tw40_ss", ("paper", "tw40_ss")), ("INR-MSMT-CSD", "inr_msmtcsd_ss", ("paper", "inr_msmtcsd_ss")),
      ("MSMT-CSD 2-tissue", "msmt_csd", ("paper", "msmt_csd")), ("NeSH", "nesh", ("paper", "nesh")),
      ("NODF", "nodf", ("paper", "nodf")), ("SHOREPred", "shorepred", ("paper", "shorepred"))]
BAND = {"sp6": {"full": (0.30, 0.55), "cons": (0.30, 0.55)}, "ss1000": {"full": (0.60, 1.10), "b1000": (0.55, 0.95)}}
SC = ["acc", "acc_l0", "f1", "wm_false", "lobe2_rec_weak", "ang_err", "afd_mae_rel", "fa_mae_wm", "md_mae_wm",
      "gm_frac_mae_brain", "csf_frac_mae_brain"]


def jl(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:  # noqa: BLE001
        return None


def new_curves(S, T, run):
    m = jl(MP / "results" / S / T / run / "metrics.json")
    sw = A.g(m, "sweep", "refit_f2f")
    if not sw or "orig weak all" not in sw:
        return None
    out = {"full": {"x": sw["wm_false"], "weak all": sw["lobe2_rec_weak"], "weak 45-60": sw["orig weak 45-60"],
                    "weak >=60": sw["orig weak >=60"]}}
    if sw.get("cons weak all") is not None:
        out["cons"] = {"x": sw["wm_false"], **{c: sw[f"cons {c}"] for c in CLS}}
    if T == "ss1000":
        b = A.g(jl(REFB / S / T / run / "metrics.json"), "sweep", "refit_f2f")
        if b:
            out["b1000"] = {"x": b["wm_false"], "weak all": b["lobe2_rec_weak"], "weak 45-60": None, "weak >=60": None}
    return out


def areas(c, T):
    r = {}
    if not c:
        return r
    for ref, band in BAND[T].items():
        if ref not in c:
            continue
        for cls in CLS:
            v = A.area(c[ref], cls, band)
            if v is not None:
                r[f"area {ref} {cls}"] = v
        r[f"covered {ref}"] = A.covered(c[ref], band)
        r[f"default_false {ref}"] = c[ref]["x"][THR.index(0.1)]
        r[f"default_weak {ref}"] = c[ref]["weak all"][THR.index(0.1)]
    return r


def new_scal(S, T, run):
    m = jl(MP / "results" / S / T / run / "metrics.json")
    if not m:
        return {}
    s = dict(m.get("summary", {}))
    for k, v in (m.get("summary_ownmask") or {}).items():
        s[f"own_{k}"] = v
    if m.get("lsn"):
        s["lsn_sigma"] = m["lsn"].get("sigma")
        s["lsn_w"] = m["lsn"].get("w")
    tr = jl(MP / "results" / S / T / run / "tracto.json")
    if tr and tr.get("mean"):
        s.update(trk(tr))
    return s


def trk(tr):
    s = {"trk_all_dice": tr["mean"].get("all_dice"), "trk_focus_dice": tr["mean"].get("focus_dice"),
         "trk_wb_dice": tr["mean"].get("wb_dice"), "trk_all_wrong": tr["mean"].get("all_wrong")}
    pb = tr.get("tdi_dice_per_bundle", {})
    for k, keys in (("CST", ["CST_left", "CST_right"]), ("CC", ["CC"]), ("SLF", [b for b in pb if b.startswith("SLF")]),
                    ("AF", ["AF_left", "AF_right"])):
        v = [pb[b] for b in keys if pb.get(b) is not None]
        s[f"trk_dice_{k}"] = float(np.mean(v)) if v else None
    if isinstance(tr.get("tractseg"), dict):
        s["tractseg_dice"] = tr["tractseg"].get("dice_mean")
        s["tractseg_focus"] = tr["tractseg"].get("dice_focus_mean")
    if isinstance(tr.get("fbc"), dict):
        s["fbc_spurious"] = tr["fbc"].get("mean")
    return s


def old_scal(S, T, kind, run):
    root = A.MINE if kind == "mine" else A.PAPER
    m = jl(root / S / T / run / "metrics.json") or {}
    s = dict(m.get("summary", {}))
    for b, v in (A.g(m, "nrmse", "per_shell") or {}).items():
        s.setdefault(f"nrmse_b{b}", v.get("nrmse_brain"))
    if not s.get("acc"):   # heldout_lsn runs keep fodf/fixel/nrmse but no summary
        s = {"acc": A.g(m, "fodf", "acc_l1"), "acc_l0": A.g(m, "fodf", "acc_l0"), "f1": A.g(m, "fixel", "wm", "fixel_f1"),
             "wm_false": A.g(m, "fixel", "wm", "method_false_fixels_per_vox")}
        for b, v in (A.g(m, "nrmse", "per_shell") or {}).items():
            s[f"nrmse_b{b}"] = v.get("nrmse_brain")
    tr = jl(OLD_TR / S / T / run / "tracto.json") if kind == "paper" else None
    if tr and tr.get("mean"):
        s.update(trk(tr))
    return s


def subject(S):
    res = {"subject": S}
    for T, meths, st in (("sp6", SP6, "S1"), ("ss1000", SS, "S2")):
        rows = []
        for label, run, (kind, orun) in meths:
            if T == "ss1000" and run in ("nesh", "nodf", "shorepred", "msmt_csd") and kind == "paper":
                pass
            new = {**areas(new_curves(S, T, run), T), **new_scal(S, T, run)}
            try:
                oc = A.curves(st, S, kind, orun)
            except Exception:  # noqa: BLE001
                oc = None
            old = {**areas(oc, T), **old_scal(S, T, kind, orun)}
            rows.append({"label": label, "run": run, "old_run": f"{kind}:{orun}", "new": new, "old": old})
        res[T] = rows
    return res


def fmt(v, d=3):
    return "-" if v is None else (f"{v:.{d}f}" if isinstance(v, float) else str(v))


def md(r):
    S = r["subject"]
    L = [f"# {S}: phase-2 (topup) vs old (no-topup)", "", "Cells: new / old. Frontier areas over the pre-specified bands.", ""]
    cols6 = [("area full weak all", "area all weak, full"), ("area cons weak 45-60", "area 45-60, cons"),
             ("area full weak >=60", "area >=60, full"), ("area cons weak all", "area all weak, cons"),
             ("default_false full", "false/vox @0.1"), ("f1", "F1"), ("acc", "ACC l>=1"), ("acc_l0", "ACC l>=0"),
             ("nrmse_b1000", "NRMSE b1000"), ("nrmse_b3000", "NRMSE b3000"), ("nrmse_nf_b1000", "NRMSE-nf b1000"),
             ("ssim_b1000", "SSIM b1000"), ("fa_mae_wm", "FA MAE wm"), ("trk_all_dice", "bundle Dice all"),
             ("trk_focus_dice", "bundle Dice focus"), ("tractseg_dice", "TractSeg Dice"), ("fbc_spurious", "FBC spurious")]
    colss = [("area full weak all", "area 3-shell ref"), ("area b1000 weak all", "area b1000 ref"),
             ("default_false full", "false/vox @0.1"), ("default_false b1000", "false/vox @0.1 b1000"), ("f1", "F1"),
             ("acc_l0", "ACC l>=0"), ("nrmse_b1000", "NRMSE b1000"), ("own_nrmse_b1000", "NRMSE b1000 own mask"),
             ("ssim_b1000", "SSIM b1000"), ("own_ssim_b1000", "SSIM own mask")]
    for T, cols in (("sp6", cols6), ("ss1000", colss)):
        L += [f"## {T}", "", "| method | " + " | ".join(c[1] for c in cols) + " |", "|---" * (len(cols) + 1) + "|"]
        for row in r[T]:
            L.append(f"| {row['label']} | " + " | ".join(f"{fmt(row['new'].get(k))} / {fmt(row['old'].get(k))}" for k, _ in cols) + " |")
        L.append("")
    return "\n".join(L)


def main():
    subs = sys.argv[1:] or SUBJ
    (P / "results").mkdir(exist_ok=True)
    allr = jl(P / "results/all_subjects.json") or {}
    for S in subs:
        r = subject(S)
        allr[S] = r
        (P / "results" / f"{S}.json").write_text(json.dumps(r, indent=1))
        (P / "results" / f"{S}.md").write_text(md(r))
        print(md(r))
    (P / "results/all_subjects.json").write_text(json.dumps(allr, indent=1))


if __name__ == "__main__":
    main()
