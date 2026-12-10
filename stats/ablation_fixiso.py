"""Ablation a2_fixiso (sp6, n = 10 held-out): A2 with the isotropic compartments fixed to the Dhollander GM / CSF responses.

Endpoints use the phase-2 definitions, imported read-only from numbers_n10/code/make_numbers.py (a2_curves, a2_area, wil, bh):
  AreaFullAll  frontier area, all weak crossings, full reference (E1 definition, band 0.30-0.55 false fixels / WM voxel)
  AreaConsMid  frontier area, weak 45-60 deg, consensus (reliable) reference (E2 definition, same band)
  False        WM false fixels / voxel at fod2fixel default (0.1)
  ACCzero      ACC l >= 0
  NRMSEb1000 / b2000 / b3000  signal NRMSE per shell (brain)
Tests: paired two-sided exact Wilcoxon (make_numbers.wil: exact unless zero / tied |d|), (a) A2 vs a2_fixiso and (b) a2_fixiso
vs INR-MSMT-CSD; one Benjamini-Hochberg family over all 2 x 7 = 14 tests of this ablation (new family, outside the paper's).
Context: A2's learned global diffusivities D1, D2 vs the effective diffusivity -ln(A_b) / b of the fixed GM / CSF responses.
Usage: ablation_fixiso.py   -> $MP/phase2/results/ablation_fixiso_n10.{md,json}
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

P = Path(os.environ["MP"]) / "phase2"
MPR = P.parent
spec = importlib.util.spec_from_file_location("make_numbers", Path(__file__).resolve().parent / "make_numbers.py")
mn = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mn)
SUBJ = mn.HO
ARMS = [("A2", "a2"), ("A2-fixiso", "a2_fixiso"), ("INR-MSMT-CSD", "inr_msmtcsd")]
KEYS = [("AreaFullAll", "frontier area, all weak, full ref (E1 def.)", False),
        ("AreaConsMid", "frontier area, weak 45-60, consensus ref (E2 def.)", False),
        ("False", "false fixels / WM voxel @0.1", True),
        ("ACCzero", "ACC (l>=0)", False),
        ("NRMSEb1000", "NRMSE b1000", True), ("NRMSEb2000", "NRMSE b2000", True), ("NRMSEb3000", "NRMSE b3000", True)]
COMPS = [("a", "A2", "A2-fixiso"), ("b", "A2-fixiso", "INR-MSMT-CSD")]


def value(S: str, run: str, key: str):
    m = mn.load(S, "sp6", run)
    if m is None:
        return None
    if key == "AreaFullAll":
        c = mn.a2_curves(S, run)
        return mn.a2_area(c["full"], "weak all") if c else None
    if key == "AreaConsMid":
        c = mn.a2_curves(S, run)
        return mn.a2_area(c["cons"], "weak 45-60") if c and c["cons"] else None
    if key == "False":
        return mn.g(m, "summary", "wm_false")
    if key == "ACCzero":
        return mn.g(m, "summary", "acc_l0")
    return mn.g(m, "summary", f"nrmse_b{key[-4:]}")


def diffusivities(S: str) -> dict:
    """A2 learned D (mm^2/s) and the fixed responses' effective D = -ln(A_b) / b per shell, from the checkpoints."""
    out = {}
    for lab, run in (("a2", "a2"), ("a2_fixiso", "a2_fixiso")):
        p = MPR / "runs" / S / "sp6" / run / "train/checkpoints/best_model.pt"
        if not p.exists():
            return out
        c = torch.load(p, map_location="cpu", weights_only=False)
        bmax = float(c["b_max"])
        b = np.asarray(c["shell_q"], float) * bmax
        if lab == "a2":
            d = np.exp(c["model"]["log_diso"].double().numpy()) / bmax   # q units -> mm^2/s; [0] fast (CSF-like), [1] slow
            out["b"] = b.round(1).tolist()
            out["a2_D_fast"], out["a2_D_slow"] = float(d[0]), float(d[1])
            out["a2_att_fast"] = np.exp(-b * d[0]).tolist()
            out["a2_att_slow"] = np.exp(-b * d[1]).tolist()
        else:
            t = np.asarray(c["iso_table"], float)   # (shells, [GM, CSF]), 1 at b = 0
            out["fix_att_gm"], out["fix_att_csf"] = t[:, 0].tolist(), t[:, 1].tolist()
            out["fix_Deff_gm"] = (-np.log(t[:, 0]) / b).tolist()
            out["fix_Deff_csf"] = (-np.log(t[:, 1]) / b).tolist()
    return out


def lsn_w(S: str, run: str):
    m = mn.load(S, "sp6", run)
    return (m or {}).get("lsn", {}) and m["lsn"].get("w")


def ms(v, f="{:.3f}"):
    v = [x for x in v if x is not None]
    return "-" if not v else (f.format(np.mean(v)) + " ± " + f.format(np.std(v, ddof=1) if len(v) > 1 else 0.0))


def main() -> None:
    per = {lab: {k: {S: value(S, run, k) for S in SUBJ} for k, _, _ in KEYS} for lab, run in ARMS}
    tests = []
    for cid, A, B in COMPS:
        for k, desc, lower in KEYS:
            common = [S for S in SUBJ if per[A][k][S] is not None and per[B][k][S] is not None]
            x, y = [per[A][k][S] for S in common], [per[B][k][S] for S in common]
            d = [a - b for a, b in zip(x, y)]
            p = mn.wil(x, y) if len(common) >= mn.MIN_TEST_N else None
            tests.append({"comp": cid, "A": A, "B": B, "key": k, "desc": desc, "lower_is_better": lower, "n": len(common),
                          "mean_A": float(np.mean(x)) if x else None, "sd_A": float(np.std(x, ddof=1)) if len(x) > 1 else None,
                          "mean_B": float(np.mean(y)) if y else None, "sd_B": float(np.std(y, ddof=1)) if len(y) > 1 else None,
                          "mean_diff": float(np.mean(d)) if d else None, "sd_diff": float(np.std(d, ddof=1)) if len(d) > 1 else None,
                          "k_A_higher": int(sum(v > 0 for v in d)), "p": p})
    for t, q in zip(tests, mn.bh([t["p"] for t in tests])):
        t["q_bh"] = q
    D = {S: diffusivities(S) for S in SUBJ}
    res = {"arm": "a2_fixiso", "family": "BH over the 14 tests of this ablation ((a) A2 vs A2-fixiso, (b) A2-fixiso vs "
           "INR-MSMT-CSD; 7 endpoints each)", "test": "paired two-sided Wilcoxon, exact null (make_numbers.wil)",
           "band": list(mn.A2_BAND), "subjects": SUBJ, "nonexact_fallbacks": list(mn.WIL_NONEXACT), "tests": tests,
           "per_subject": per, "diffusivities": D, "lsn_w": {S: {r: lsn_w(S, r) for r in ("a2", "a2_fixiso")} for S in SUBJ}}
    (P / "results/ablation_fixiso_n10.json").write_text(json.dumps(res, indent=1))

    def f(v, s="{:.3f}"):
        return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else s.format(v)

    L = ["# Ablation a2_fixiso (sp6, n = 10 held-out)", "",
         "A2 (learned per-b shell weighting + lobe layer, paper config, seed 0, 40 epochs, last epoch) with ONE change: the two "
         "isotropic compartments use the FIXED Dhollander GM / CSF responses (per-shell l=0 value / its b=0 value, from "
         "dwi2response dhollander on b0 + training volumes in mask_full, = the responses INR-MSMT-CSD uses) instead of "
         "exp(-b D_j) with learned global D_j; f_j learned per voxel. Trainer flag ISO_DH=1 (methods/a2/code/train_tf.py, "
         "md5 70b22282, unchanged). Scored with phase2/code/score_p2.py (refit readout, 11-threshold fod2fixel sweep, full + "
         "consensus reference).", "",
         f"Tests: {res['test']}; q = Benjamini-Hochberg within this ablation's own family of 14 tests. k/n = subjects where "
         f"the first arm is higher. Frontier band {mn.A2_BAND[0]:.2f}-{mn.A2_BAND[1]:.2f} false fixels / WM voxel.", "",
         "| endpoint | A2 | A2-fixiso | INR-MSMT-CSD |", "|---|---|---|---|"]
    for k, desc, _ in KEYS:
        L.append(f"| {desc} | " + " | ".join(ms(list(per[lab][k].values())) for lab, _ in ARMS) + " |")
    for cid, A, B in COMPS:
        L += ["", f"## ({cid}) {A} vs {B}", "", "| endpoint | diff (first - second), mean ± SD | first higher (k/n) | p | q (BH, 14) |",
              "|---|---|---|---|---|"]
        for t in tests:
            if t["comp"] == cid:
                L.append(f"| {t['desc']} | {f(t['mean_diff'], '{:+.4f}')} ± {f(t['sd_diff'], '{:.4f}')} | {t['k_A_higher']}/{t['n']} | "
                         f"{f(t['p'], '{:.4f}')} | {f(t['q_bh'], '{:.4f}')} |")
    L += ["", "## Isotropic diffusivities (context)", "",
          "A2: learned global D (mm^2/s; fast = CSF-like, slow = GM-like). A2-fixiso: effective D = -ln(A_b) / b of the fixed "
          "response per shell (b1000 / b2000 / b3000).", "",
          "| subject | A2 D_fast | A2 D_slow | fixed CSF D_eff (b1k/2k/3k) | fixed GM D_eff (b1k/2k/3k) |", "|---|---|---|---|---|"]
    for S in SUBJ:
        d = D[S]
        if "a2_D_fast" in d and "fix_Deff_gm" in d:
            L.append(f"| {S} | {d['a2_D_fast']:.2e} | {d['a2_D_slow']:.2e} | " + " / ".join(f"{x:.2e}" for x in d["fix_Deff_csf"]) +
                     " | " + " / ".join(f"{x:.2e}" for x in d["fix_Deff_gm"]) + " |")
    ok = [d for d in D.values() if "a2_D_fast" in d and "fix_Deff_gm" in d]
    if ok:
        L.append("| mean | {:.2e} | {:.2e} | {} | {} |".format(
            np.mean([d["a2_D_fast"] for d in ok]), np.mean([d["a2_D_slow"] for d in ok]),
            " / ".join(f"{x:.2e}" for x in np.mean([d["fix_Deff_csf"] for d in ok], 0)),
            " / ".join(f"{x:.2e}" for x in np.mean([d["fix_Deff_gm"] for d in ok], 0))))
        L += ["", "Mean attenuation per shell (b1k/2k/3k): A2 fast " + " / ".join(f"{x:.4f}" for x in np.mean([d["a2_att_fast"] for d in ok], 0)) +
              ", A2 slow " + " / ".join(f"{x:.4f}" for x in np.mean([d["a2_att_slow"] for d in ok], 0)) +
              "; fixed CSF " + " / ".join(f"{x:.4f}" for x in np.mean([d["fix_att_csf"] for d in ok], 0)) +
              ", fixed GM " + " / ".join(f"{x:.4f}" for x in np.mean([d["fix_att_gm"] for d in ok], 0)) + "."]
    if mn.WIL_NONEXACT:
        L += ["", f"Non-exact Wilcoxon fallbacks (n, zeros, ties): {mn.WIL_NONEXACT}"]
    L += ["", "Per-subject values: ablation_fixiso_n10.json (per_subject); run details: DEVIATIONS.md row 2026-12-08 a2_fixiso."]
    (P / "results/ablation_fixiso_n10.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
