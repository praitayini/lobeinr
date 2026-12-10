"""Phase-2 stand-in for heldout_lsn/code/analyze.py (curves / area / THR / MINE only), reading the phase-2 sweeps the same
way as make_numbers.py's a2_curves(): every phase-2 sp6 run carries its own angle bins ("orig ...") and consensus
recall ("cons ..."). SHOREPred is dropped on its two training-split subjects, as in make_numbers.py."""
import json
import os
from pathlib import Path

import numpy as np

MP = Path(os.environ["MIDL_MP"])
MINE = MP / "results"
THR = [0.02, 0.04, 0.06, 0.08, 0.1, 0.12, 0.15, 0.2, 0.25, 0.3, 0.4]
SP_TRAIN = {"hcp_sub111312", "hcp_sub125525"}
TSET = {"S1": "sp6", "S2": "ss1000"}


def curves(setting, S, kind, run):
    """{ref: {"x": [...], cls: [...]}} with ref in full / cons (S1 only); kind is ignored (one results tree)."""
    if run == "shorepred" and S in SP_TRAIN:
        return None
    p = MINE / S / TSET[setting] / run / "metrics.json"
    if not p.exists():
        return None
    sw = json.loads(p.read_text()).get("sweep", {}).get("refit_f2f")
    if not sw:
        return None
    assert list(sw["fmls_peak_value"]) == THR, (S, run)
    out = {"full": {"x": sw["wm_false"], "weak all": sw["lobe2_rec_weak"],
                    "weak 45-60": sw.get("orig weak 45-60"), "weak >=60": sw.get("orig weak >=60")}}
    if setting == "S1" and "cons weak all" in sw:
        out["cons"] = {"x": sw["wm_false"], **{c: sw[f"cons {c}"] for c in ("weak all", "weak 45-60", "weak >=60")}}
    return out


def interp(c, cls, x0):
    x, y = np.asarray(c["x"], float), np.asarray(c[cls], float)
    o = np.argsort(x)
    return np.interp(x0, x[o], y[o])


def area(c, cls, band):
    if c is None or c.get(cls) is None:
        return None
    xs = np.linspace(band[0], band[1], 501)
    trapz = getattr(np, "trapezoid", None) or np.trapz
    return float(trapz(interp(c, cls, xs), xs) / (band[1] - band[0]))
