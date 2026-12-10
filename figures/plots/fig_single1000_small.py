"""MOCK of Fig 9 (compact, ~0.55 text width, for a side-caption layout). Single shell b=1000, held-out subjects:
ACC (l>=0) vs false fixels per WM voxel; small points: subjects, large: mean +- SD. Same data/colours as
plots/fig_single1000_nonodf.py; legend moved inside the empty gap between NeSH and SHOREPred.
Usage: fig_single1000_small.py -> $FIG_OUT/fig9_small.{png,pdf}
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PLOTS = HERE
OUT = Path(os.environ["FIG_OUT"])
sys.path.insert(0, str(PLOTS / "fig12"))
sys.path.insert(0, str(PLOTS))
import fig_bundles as FB  # noqa: E402,F401  (sets the shared rcParams first)
import heros_nonodf as H  # noqa: E402
from style import LINE, METHOD  # noqa: E402
from common import load, plt, subjects  # noqa: E402

FS = float(os.environ.get("FSV", 7.0))
W, HT = float(os.environ.get("W9", 3.3)), float(os.environ.get("H9", 2.3))
plt.rcParams.update(dict(H.RC, **{"font.size": FS}))
MS = [("msmt_csd", "msmt_csd", "Two-tissue CSD"), ("nesh", "nesh", "NeSH"), ("shorepred", "shorepred", "SHOREPred"),
      ("inr_msmtcsd_ss", "inr_msmtcsd", "INR-MSMT-CSD"),
      ("tw40_ss", "fixedll", "LobeINR (fixed)\n− lobe layer"), ("r2b_ss", "fixed", "LobeINR (fixed)"), ("a2", "r2b", "LobeINR")]

fig = plt.figure(figsize=(W, HT))
L, B, R, T = 0.47, 0.36, 0.06, 0.06   # margins in inches
ax = fig.add_axes([L / W, B / HT, 1 - (L + R) / W, 1 - (B + T) / HT])
info = {}
for run, col, lab in MS:
    pts = []
    for S in subjects("heldout"):
        sm = (load(S, "ss1000", run) or {}).get("summary", {})
        if sm.get("acc_l0") is not None and sm.get("wm_false") is not None:
            pts.append((sm["wm_false"], sm["acc_l0"]))
    info[run] = len(pts)
    if not pts:
        continue
    x, y = np.array(pts).T
    ax.scatter(x, y, s=4, color=METHOD[col], alpha=0.6, lw=0)
    lab = f"{lab} (n={len(x)})" if run == "shorepred" else lab
    ax.errorbar(x.mean(), y.mean(), xerr=x.std(ddof=1) if len(x) > 1 else None, yerr=y.std(ddof=1) if len(y) > 1 else None,
                fmt="o", ms=3.6, color=LINE[col], mfc=METHOD[col], mec=LINE[col], mew=0.6, lw=0.8, label=lab)
    info[run + "_mean"] = [float(x.mean()), float(y.mean())]
ax.set_xlabel("False fixels / WM voxel", fontsize=FS, labelpad=2)
ax.set_ylabel("ACC (ℓ ≥ 0)", fontsize=FS, labelpad=2)
ax.tick_params(labelsize=FS, length=2.5, pad=1.5)
ax.set_xlim(0.6, 3.95)
ax.set_xticks([1, 2, 3])
for s_ in ("top", "right"):
    ax.spines[s_].set_visible(False)
ax.legend(frameon=False, fontsize=FS, loc="upper left", bbox_to_anchor=(0.39, 1.02), handletextpad=0.2, borderaxespad=0,
          labelspacing=0.35, handlelength=1.0)
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"fig9_small.{ext}", dpi=200 if ext == "png" else None)
plt.close(fig)
print("wrote", OUT / "fig9_small.png", json.dumps(info))
