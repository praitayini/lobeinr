"""Final Figure 8 (ablation): (a) mean 45-60 deg frontier curves (reliable ref.) for LobeINR and its three ablations,
(b) table of paired change from each component (LobeINR minus the variant without it), 3 components x 4 metrics.
Data loading and paired effects are imported unchanged from fig8_simple/make_fig8_simple.py (load, effect); the
12 cell values are checked against results/figures/fig8_c2.json. Writes to $FIG_OUT:
fig_ablation_b.png/pdf and fig_ablation_b.json.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
OUTD = Path(os.environ["FIG_OUT"])
sys.path.insert(0, str(HERE / "fig8_simple"))
import make_fig8_simple as F  # noqa: E402  (registers TeX Gyre Heros, rcParams)
from make_fig8_simple import GREY, darker, plt, _mpl, _style, Rectangle  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

FS, FSS, FST = 7.0, 6.5, 7.5
_mpl.rcParams.update({"font.size": FS, "xtick.labelsize": FSS, "ytick.labelsize": FSS, "legend.fontsize": FSS,
                      "mathtext.bf": "TeX Gyre Heros:bold"})
W_IN, H_IN = 6.0, 2.4
COMP = ("lobe", "weight", "diff")
MET = ("false", "full_all", "cons_mid", "full_wide")
LOWER_BETTER = {"false": True, "full_all": False, "cons_mid": False, "full_wide": False}
COL = {"a2": "#23518f", "a2ll": "#5f9bd3", "r2b": "#2f8a8a", "fix": "#5c5c5c"}
LS = {"a2": "-", "a2ll": "--", "r2b": "-", "fix": "-."}
LW = {"a2": 1.7, "a2ll": 1.1, "r2b": 1.1, "fix": 1.1}
LAB = {"a2": "LobeINR", "a2ll": "LobeINR − lobe layer", "r2b": "LobeINR (fixed)", "fix": "LobeINR, fixed $D_1$, $D_2$"}
ROW = {"lobe": ("Lobe layer", _style.HEAD["a2ll"]),
       "weight": ("Learned weighting", darker(COL["r2b"], 0.8)),
       "diff": (r"Learned $\mathbf{D_1}$, $\mathbf{D_2}$", "#3d3d3d")}
HEAD = {"false": "False\nfixels ↓", "full_all": "All\nweak ↑", "cons_mid": "45–60° ↑", "full_wide": "≥60° ↑"}
BLUE, ORANGE = "#cfe0f1", "#f3dcc8"


def cell_text(v):
    if abs(v) < 0.0005:
        return "0.000"
    return f"{v:+.3f}".replace("-", "−")


def sty(ax):
    ax.tick_params(length=2, width=0.5, pad=1.5, colors=GREY)
    for s in ("left", "bottom"):
        ax.spines[s].set_linewidth(0.5)
        ax.spines[s].set_color(_style.HAIR)
    ax.grid(axis="y", alpha=0.25, lw=0.4)


def effects(D):
    ref = json.loads((HERE.parents[1] / "results/figures/fig8_c2.json").read_text())["effects"]
    E = {}
    for f in COMP:
        for k in MET:
            e = F.effect(D, f, k)
            d = e["d"]
            n_worse = int((d > 0).sum() if LOWER_BETTER[k] else (d < 0).sum())
            r = ref[f"{f}|{k}"]
            assert abs(r["mean"] - e["mean"]) < 1e-12 and r["n_better"] == e["n_better"] and r["n_worse"] == n_worse, f"{f}|{k}"
            shade = "better" if e["n_better"] >= 9 else ("worse" if n_worse >= 9 else "none")
            E[f"{f}|{k}"] = {"mean": e["mean"], "printed": cell_text(e["mean"]), "n_better": e["n_better"], "n_worse": n_worse,
                             "n": e["n"], "shade": shade, "sd": e["sd"], "ci95": e["ci95"],
                             "d_per_subject": [float(x) for x in d]}
    return E


def panel_a(fig, C, subs, info):
    ax = fig.add_axes([0.072, 0.165, 0.318, 0.715])
    ax.axvspan(*F.BAND, color="#e8ecef", lw=0, zorder=0)
    info["curves"], info["dots_default_threshold"] = {}, {}
    for m in ("r2b", "fix", "a2ll", "a2"):
        cs = [C[m][s]["cons"] for s in subs]
        x, y = np.mean([c["x"] for c in cs], 0), np.mean([c["weak 45-60"] for c in cs], 0)
        ax.plot(x, y, LS[m], color=COL[m], lw=LW[m], zorder=5 if m == "a2" else 3)
        ax.plot(x[F.K_DEF], y[F.K_DEF], "o", ms=3.2, color=COL[m], mec=darker(COL[m]), mew=0.5, zorder=6)
        info["curves"][m] = {"label": LAB[m], "thresholds": F.AN.THR, "x_false_fixels": x.tolist(), "y_weak_45_60": y.tolist()}
        info["dots_default_threshold"][m] = {"x": float(x[F.K_DEF]), "y": float(y[F.K_DEF])}
    ax.set_xlim(0.1, 0.8)
    ax.set_xticks([0.2, 0.4, 0.6, 0.8])
    ax.set_ylim(0, 0.27)
    ax.set_yticks([0, 0.05, 0.10, 0.15, 0.20, 0.25])
    ax.set_xlabel("false fixels / WM voxel", color=GREY, labelpad=1)
    ax.set_ylabel("weak 45–60° recall", color=GREY, labelpad=2)
    sty(ax)
    hs = [Line2D([], [], ls=LS[m], color=COL[m], lw=LW[m]) for m in ("a2", "a2ll", "r2b", "fix")]
    ax.legend(hs, [LAB[m] for m in ("a2", "a2ll", "r2b", "fix")], loc="lower right", frameon=False, handlelength=1.7,
              handletextpad=0.5, labelspacing=0.3, borderaxespad=0.1, fontsize=FSS)
    ax.set_title("(a) 45–60° crossings, reliable ref.", loc="left", fontsize=FST, pad=4, x=-0.16)


def panel_b(fig, E, info):
    tab = fig.add_axes([0.578, 0.035, 0.417, 0.665])
    tab.set_xlim(0, 4)
    tab.set_ylim(3, 0)
    tab.axis("off")
    for i, f in enumerate(COMP):
        for j, k in enumerate(MET):
            e = E[f"{f}|{k}"]
            fc = {"better": BLUE, "worse": ORANGE, "none": "white"}[e["shade"]]
            tc = {"better": "#1f3a5f", "worse": "#8a4a1a", "none": "#555555"}[e["shade"]]
            tab.add_patch(Rectangle((j + 0.04, i + 0.05), 0.92, 0.9, fc=fc, ec="#d5dade", lw=0.5))
            tab.text(j + 0.5, i + 0.40, e["printed"], ha="center", va="center", fontsize=FS, color=tc)
            tab.text(j + 0.5, i + 0.73, f"{e['n_better']}/10", ha="center", va="center", fontsize=FSS, color=GREY)
    for j, k in enumerate(MET):
        tab.text(j + 0.5, -0.10, HEAD[k], ha="center", va="bottom", fontsize=FSS,
                 color=_style.ERROR if k == "false" else "#333333", linespacing=1.0)
    tab.plot([1.06, 3.94], [-0.66] * 2, color="#9aa3aa", lw=0.5, clip_on=False)
    tab.text(2.5, -0.70, "frontier area", ha="center", va="bottom", fontsize=FSS, color=GREY)
    for i, f in enumerate(COMP):
        tab.text(-0.08, i + 0.5, ROW[f][0], ha="right", va="center", fontsize=FSS, color=ROW[f][1], fontweight="bold")
    fig.text(0.415, 0.965, "(b) Change from each component", ha="left", va="top", fontsize=FST)
    info["table"] = {f"{f}|{k}": {kk: E[f"{f}|{k}"][kk] for kk in ("mean", "printed", "n_better", "n_worse", "shade")}
                     for f in COMP for k in MET}


def main():
    subs, C, D = F.load()
    E = effects(D)
    info = {"subjects": subs, "band": F.BAND, "default_threshold": 0.1, "contrast": {"lobe": "a2 - a2ll", "weight": "a2 - r2b",
            "diff": "a2 - a2_fixiso"}, "shading": "blue: n_better >= 9/10; orange: n_worse >= 9/10",
            "metrics": {"false": "false fixels / WM voxel at threshold 0.1 (lower better)", "full_all": "frontier area, all weak, full ref.",
                        "cons_mid": "frontier area, 45-60 deg, reliable ref.", "full_wide": "frontier area, >=60 deg, full ref."}}
    fig = plt.figure(figsize=(W_IN, H_IN))
    panel_a(fig, C, subs, info)
    panel_b(fig, E, info)
    info["effects"] = E
    for ext in ("png", "pdf"):
        fig.savefig(OUTD / f"fig_ablation_b.{ext}", dpi=200)
    plt.close(fig)
    (OUTD / "fig_ablation_b.json").write_text(json.dumps(info, indent=1))
    for k, v in info["table"].items():
        print(f"{k:16s} {v['printed']:>7s}  {v['n_better']}/10 better  {v['n_worse']}/10 worse  shade={v['shade']}  mean={v['mean']:+.5f}")
    for m, v in info["dots_default_threshold"].items():
        print(f"dot {m:5s} x={v['x']:.4f} y={v['y']:.4f}")


if __name__ == "__main__":
    main()
