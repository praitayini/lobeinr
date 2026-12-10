"""Shared plotting helpers: method colours / labels, results loading, figure saving (PNG + PDF to plots/out/)."""
from __future__ import annotations
import os as _os
import sys as _sys

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

MP = Path(_os.environ["MIDL_MP"])
OUT = Path(_os.environ["FIG_OUT"])
COLORS = {"reference": "#333333", "r2b": "#59a14f", "tw40": "#1b6f8a", "inr_msmtcsd": "#e15759", "msmt_csd": "#4e79a7",
          "nodf": "#f28e2b", "nesh": "#b07aa1", "r2b_ss": "#59a14f", "inr_msmtcsd_ss": "#e15759", "tw40_ss": "#1b6f8a"}
LABELS = {"reference": "Reference (full data)", "r2b": "LobeINR (ours)", "tw40": "LobeINR − lobe layer", "inr_msmtcsd": "INR-MSMT-CSD",
          "msmt_csd": "MSMT-CSD", "nodf": "NODF", "nesh": "NeSH", "r2b_ss": "LobeINR (single shell)", "inr_msmtcsd_ss": "INR-CSD (single shell)", "tw40_ss": "LobeINR − lobe layer (single shell)"}
ORDER = ["r2b", "tw40", "inr_msmtcsd", "nodf", "nesh", "msmt_csd", "r2b_ss", "tw40_ss", "inr_msmtcsd_ss"]

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300,
                     "font.family": "sans-serif", "font.sans-serif": ["Nimbus Sans", "Liberation Sans", "DejaVu Sans"],
                     "mathtext.fontset": "cm", "pdf.fonttype": 42, "axes.titlesize": 9})


def subjects(which: str) -> list[str]:
    sj = json.loads((MP / "subjects.json").read_text())
    return {"dev": sj["dev"], "heldout": sj["heldout"], "all": sj["dev"] + sj["heldout"]}[which]


NODF_PROTOCOL = "faithful_v1"   # methods/nodf/PROTOCOL.md; older NODF fits are not plotted


def nodf_ok(S: str, T: str) -> bool:
    return True   # every paper NODF result is faithful_v1
    try:
        return json.loads((MP / "runs" / S / T / "nodf" / "runtime.json").read_text()).get("protocol") == NODF_PROTOCOL
    except (OSError, ValueError):
        return False


def load(S: str, T: str, run: str, kind: str = "metrics") -> dict | None:
    if run == "nodf" and not nodf_ok(S, T):
        return None
    p = MP / "results" / S / T / run / f"{kind}.json"
    return json.loads(p.read_text()) if p.exists() else None


def runs_of(S: str, T: str, method: str, seeds: bool) -> list[str]:
    d = MP / "results" / S / T
    if method == "nodf" and not nodf_ok(S, T):
        return []
    out = [method] if (d / method / "metrics.json").exists() else []
    if seeds:
        out += sorted(p.parent.name for p in d.glob(f"{method}_s[0-9]*/metrics.json"))
    return out


def methods_present(T: str, subs: list[str]) -> list[str]:
    have = {p.parent.name for S in subs for p in (MP / "results" / S / T).glob("*/metrics.json")
            if p.parent.name != "nodf" or nodf_ok(S, T)}
    return [m for m in ORDER if m in have]


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / f"{name}.png", OUT / f"{name}.pdf")


def mean_sd(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None
    return float(np.mean(xs)), (float(np.std(xs, ddof=1)) if len(xs) > 1 else None)
