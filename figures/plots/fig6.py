"""Fig 6 (paper fig:ablation, \\figor{fig6_dev}): (a)-(c) development subject, (d) held-out subjects.
(a) weak second-fiber recall vs false fixels per WM voxel (refit readout, fod2fixel threshold sweep), ours vs the
    no-lobe-layer model, 3 seeds each; points: the regularizer-sweep runs (NN/LAP x13.1, with and without the lobe layer)
    at fod2fixel 0.1.
(b) ours (3 seeds) vs the true per-shell loss, refit (solid) and native (dashed) readouts, rule 45 deg / 0.1, swept over
    the amplitude cutoff.
(c) readout stage trace of ours (solid) and the no-lobe model (dashed) on the same plane: raw three-lobe
    decomposition -> merge -> mass cutoff -> amplitude cutoff.
(d) single shell b=1000 (ss1000; 6 directions + b0), held-out subjects: ACC (l>=0) vs false fixels per WM voxel,
    MSMT-CSD, NeSH, NODF, INR-CSD, no lobe layer, ours
    (small points = subjects, large = mean +- SD).
(a) and (d) read this tree's results/; (b) and (c) read the frozen b_midl analyses (free_checks, physics_runs) read-only.
Usage: fig6.py   (--subjects is accepted and ignored)
"""
import argparse
import json
from pathlib import Path

import numpy as np

def _mpl_fs():
    import matplotlib
    return matplotlib.rcParams['font.size']


from common import COLORS, LABELS, load, plt, runs_of, save, subjects

BM = Path("/nonexistent_bmidl")
P2C = BM / "free_checks/p2_curve/out"
TRACE = BM / "free_checks/out"
PHYS = BM / "physics_runs"
DEV = subjects("dev")[0]
C_P2 = "#9c755f"
STAGES = [("b", "raw"), ("c", "merge"), ("d_rmax", "mass"), ("d", "amplitude")]


def rd(p: Path) -> dict:
    return json.loads(p.read_text())


def panel_a(ax):
    for m, ls in (("r2b", "-"), ("tw40", "--")):
        for i, r in enumerate(runs_of(DEV, "sp6", m, True)):
            sw = (load(DEV, "sp6", r) or {}).get("sweep", {}).get("refit_f2f")
            if not sw:
                continue
            o = np.argsort(sw["wm_false"])
            ax.plot(np.array(sw["wm_false"])[o], np.array(sw["lobe2_rec_weak"])[o], ls, color=COLORS[m], lw=0.8,
                    alpha=0.9, label={"r2b": "ours", "tw40": "− lobe layer"}[m] if i == 0 else None)
    for run, m in (("reg13", "r2b"), ("reg13_nolobe", "tw40")):   # midl_paper/eval/score.py, fod2fixel refit at 0.1 (f2f01)
        sw = (load(DEV, "sp6", run) or {}).get("sweep", {}).get("refit_f2f")
        k = list(sw["fmls_peak_value"]).index(0.1)
        x, y = sw["wm_false"][k], sw["lobe2_rec_weak"][k]
        ax.plot(x, y, "o", ms=3.5, mfc="white", mec=COLORS[m], mew=1.0,
                label="reg. ×13.1" if m == "r2b" else None)
    ax.set_xlim(0.2, 1.0)
    ax.set_ylabel("Weak 2nd-fiber recall")
    ax.set_title("(a) Lobe layer", loc="left")
    ax.legend(frameon=False, fontsize=_mpl_fs(), loc="lower right", handlelength=1.2, borderaxespad=0.0, handletextpad=0.3, labelspacing=0.2)


def curve(d: dict, kind: str):
    ks = sorted((k for k in d if k.startswith(f"{kind}|45|0.1|")), key=lambda k: float(k.rsplit("|", 1)[1]))
    x, y = np.array([d[k]["wm_false"] for k in ks]), np.array([d[k]["lobe2_rec_weak"] for k in ks])
    o = np.argsort(x)
    return x[o], y[o]


def panel_b(ax):
    from matplotlib.lines import Line2D
    for kind, ls in (("refit", "-"), ("own", "--")):
        for s in ("R2b_s0", "R2b_s1", "R2b_s2"):
            ax.plot(*curve(rd(P2C / f"{s}.json"), kind), ls, color=COLORS["r2b"], lw=0.8)
        ax.plot(*curve(rd(P2C / "P2_pershell.json"), kind), ls, color=C_P2, lw=1.0)
    h = [Line2D([], [], color=COLORS["r2b"], lw=1), Line2D([], [], color=C_P2, lw=1), Line2D([], [], color="k", lw=0.8),
         Line2D([], [], color="k", lw=0.8, ls="--")]
    ax.legend(h[:2], ["ours", "per-shell loss"], frameon=False, fontsize=_mpl_fs(), loc="lower right",
              handlelength=1.2, borderaxespad=0.0, handletextpad=0.3, labelspacing=0.2)
    ax.set_xlim(0.2, 1.0)
    ax.set_title("(b) Per-shell loss", loc="left")


def panel_c(ax):
    for m, f, ls in (("r2b", "trace_R2b_s0.json", "-"), ("tw40", "trace_TW40_s0.json", "--")):
        t = rd(TRACE / f)
        x, y = [t[k]["wm_false"] for k, _ in STAGES], [t[k]["lobe2_rec_weak"] for k, _ in STAGES]
        ax.plot(x, y, ls, marker="o", ms=2.5, color=COLORS[m], lw=0.9, label={"r2b": "Ours", "tw40": "−LL"}[m])
        if m == "r2b":
            for (_, lab), xi, yi in zip(STAGES, x, y):
                off, kw = ((7, -2), dict(va="center")) if lab == "amplitude" else ((3, 3), {})   # right of the rising lines
                ax.annotate(lab, (xi, yi), xytext=off, textcoords="offset points", fontsize=_mpl_fs(), **kw)
    ax.set_xlim(0.2, 2.0)
    ax.set_ylim(0.19, 0.38)
    ax.legend(frameon=False, fontsize=_mpl_fs(), loc="center right", handlelength=1.2, borderaxespad=0.0, handletextpad=0.3, labelspacing=0.2)
    ax.set_title("(c) Readout stages", loc="left")


def panel_d(ax):
    ms = [("msmt_csd", "MSMT-CSD"), ("nesh", "NeSH"), ("nodf", "NODF"), ("inr_msmtcsd_ss", "INR-MSMT-CSD"), ("tw40_ss", "− lobe layer"), ("r2b_ss", "LobeINR")]
    n = 0
    for m, lab in ms:
        pts = []
        for S in subjects("heldout"):
            s = (load(S, "ss1000", m) or {}).get("summary", {})
            if s.get("acc_l0") is not None and s.get("wm_false") is not None:
                pts.append((s["wm_false"], s["acc_l0"]))
        if not pts or (m == "nodf" and len(pts) < sum(load(S, "ss1000", "r2b_ss") is not None for S in subjects("heldout"))):
            continue   # NODF only once every subject has a faithful fit (no mixed n)
        n = max(n, len(pts))
        x, y = np.array(pts).T
        ax.scatter(x, y, s=3, color=COLORS[m], alpha=0.5)
        ax.errorbar(x.mean(), y.mean(), xerr=x.std(ddof=1) if len(x) > 1 else None, yerr=y.std(ddof=1) if len(y) > 1 else None,
                    fmt="o", ms=3.5, color=COLORS[m], mec="k", mew=0.3, lw=0.6)
        ax.annotate(lab, (x.mean(), y.mean()), xytext=(4, -2), textcoords="offset points", fontsize=_mpl_fs(), color=COLORS[m])
    ax.set_ylabel("ACC ($l\\geq0$)")
    ax.set_title(f"(d) b=1000 only (n={n})", loc="left")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", default=None)
    ap.parse_args()
    fig, axs = plt.subplots(1, 4, figsize=(6.0, 1.9))
    plt.subplots_adjust(wspace=0.45)
    panel_a(axs[0])
    panel_b(axs[1])
    axs[1].sharey(axs[0])
    panel_c(axs[2])
    panel_d(axs[3])
    fig.supxlabel("False fixels per WM voxel", fontsize=8, y=-0.06)
    save(fig, "fig6_dev")


if __name__ == "__main__":
    main()
