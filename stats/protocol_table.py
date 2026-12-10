"""Protocol plot table (hcp_sub102816): voxel-wise MSMT-CSD (WM lmax 8 main, lmax 4 appendix; fit on b0 + train of each
setting, as sp6), A2 (LobeINR, sp6 recipe, lobe weights calibrated per setting: phase2/calib/) and INR-MSMT-CSD (its sp6
recipe) at 6, 9, 12, 18, 24, 30 directions per shell, scored like sp6 (frontier areas over the sp6 band 0.30-0.55, full
and consensus reference), plus LobeINR fixed at 6. sp30 has no withheld volumes: fODF/fixel-level metrics only
(score_sp30.py). N = MSMT-CSD-equivalent directions per shell: where the MSMT-CSD lmax 8 curve (6..30) reaches the run's
area, linear in directions between measured settings (">30" beyond the last point, "<6" below the first).
Usage: protocol_table.py -> $MP/phase2/results/protocol_hcp_sub102816.{md,json}"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_p2 as A  # noqa: E402

S = "hcp_sub102816"
TS = ("sp6", "sp9", "sp12", "sp18", "sp24", "sp30")
CAL = Path(os.environ["CALIB_DIR"])
rows = []
for T in TS:
    for R in ("msmt_csd", "msmt_csd_l4"):
        rows.append((f"MSMT-CSD l{8 if R == 'msmt_csd' else 4} @{T[2:]}", T, R))
for R, name in (("a2", "A2"), ("inr_msmtcsd", "INR-MSMT-CSD")):
    rows += [(f"{name} @{T[2:]}", T, R) for T in TS]
rows.append(("LobeINR fixed @6", "sp6", "r2b"))
out = {}
for lab, T, R in rows:
    c = A.new_curves(S, T, R)
    if not c:
        continue
    a = A.areas(c, "sp6")
    s = A.new_scal(S, T, R)
    out[lab] = {"setting": T, "run": R, **a, **{k: s.get(k) for k in ("acc", "acc_l0", "f1", "wm_false", "lobe2_rec_weak", "nrmse_b1000", "nrmse_b3000")}}
    if R == "a2" and T != "sp6" and (CAL / f"{S}_{T}.json").exists():
        out[lab]["lobe_weights"] = json.loads((CAL / f"{S}_{T}.json").read_text())["lobe_weights"]
DIRS = [int(T[2:]) for T in TS]


def n_equiv(v, key):
    xs = [(d, out[f"MSMT-CSD l8 @{d}"][key]) for d in DIRS if f"MSMT-CSD l8 @{d}" in out and out[f"MSMT-CSD l8 @{d}"].get(key) is not None]
    if v is None or len(xs) < 2:
        return None
    if v < xs[0][1]:
        return "<6"
    for (d0, a0), (d1, a1) in zip(xs, xs[1:]):
        if a0 <= v <= a1 and a1 > a0:
            return round(d0 + (v - a0) / (a1 - a0) * (d1 - d0), 1)
    return f">{xs[-1][0]}" if v > xs[-1][1] else None


NK = (("area full weak all", "N (all-weak area)"), ("area cons weak 45-60", "N (45-60 cons area)"))
for lab, v in out.items():
    if not lab.startswith("MSMT"):
        v["N_msmt_l8_equiv"] = {k: n_equiv(v.get(k), k) for k, _ in NK}
K = [("area full weak all", "area all-weak full"), ("area cons weak 45-60", "area 45-60 cons"), ("area full weak >=60", "area >=60 full"),
     ("default_false full", "false/vox @0.1"), ("f1", "F1"), ("acc", "ACC l>=1"), ("acc_l0", "ACC l>=0"), ("nrmse_b3000", "NRMSE b3000")]
f = lambda v: "-" if v is None else f"{v:.3f}"  # noqa: E731
L = [f"# Protocol plot, {S}: MSMT-CSD, A2 and INR-MSMT-CSD vs directions per shell (band 0.30-0.55)", "",
     "| run | " + " | ".join(n for _, n in K) + " |", "|---" * (len(K) + 1) + "|"]
L += [f"| {lab} | " + " | ".join(f(v.get(k)) for k, _ in K) + " |" for lab, v in out.items()]
L += ["", "## MSMT-CSD-equivalent directions per shell (N)", "",
      "N = directions per shell at which MSMT-CSD lmax 8 reaches the run's area (linear between measured settings).", "",
      "| directions | A2 N (all-weak) | INR-MSMT-CSD N (all-weak) | A2 N (45-60 cons) | INR-MSMT-CSD N (45-60 cons) |", "|---|---|---|---|---|"]
for d in DIRS:
    g = lambda nm, k: (out.get(f"{nm} @{d}", {}).get("N_msmt_l8_equiv") or {}).get(k)  # noqa: E731
    L.append(f"| {d} | {g('A2', NK[0][0])} | {g('INR-MSMT-CSD', NK[0][0])} | {g('A2', NK[1][0])} | {g('INR-MSMT-CSD', NK[1][0])} |".replace("None", "-"))
L += ["", "A2 lobe weights per setting (calibrated, phase2/calib/): " + ", ".join(
    f"@{v['setting'][2:]}: DARD {v['lobe_weights']['LAMBDA_DARD']:.3g} DSEP {v['lobe_weights']['LAMBDA_DSEP']:.3g}" for v in out.values() if "lobe_weights" in v),
      "", "sp30: no withheld volumes (signal metrics n/a); covered flags: " + ", ".join(f"{lab}: {v.get('covered full')}" for lab, v in out.items())]
P = Path(os.environ["MP"]) / "phase2/results"
(P / f"protocol_{S}.md").write_text("\n".join(L) + "\n")
(P / f"protocol_{S}.json").write_text(json.dumps(out, indent=1))
print("\n".join(L))
