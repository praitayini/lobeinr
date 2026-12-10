"""MOCKS of Figure 8 (ablation), two simpler re-plots of fig8_simple option 3.
Data loading and paired effects are imported unchanged from ../fig8_simple/make_fig8_simple.py (load, effect).
Writes only next to this script: bars.png/pdf, table.png/pdf, fig8_c2.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
OUTD = Path(__file__).resolve().parent
sys.path.insert(0, str(OUTD.parent / "fig8_simple"))
import make_fig8_simple as F  # noqa: E402  (sets fonts / rcParams as option 3)
from make_fig8_simple import FS, FSS, GREY, darker, plt, _mpl, _style, Rectangle  # noqa: E402

ERR = _style.ERROR
COMP = ("lobe", "weight", "diff")
MET = ("false", "full_all", "cons_mid", "full_wide")
SIGN = {"false": -1.0, "full_all": 1.0, "cons_mid": 1.0, "full_wide": 1.0}
BAR = {"lobe": "#5f9bd3", "weight": "#2f8a8a", "diff": "#5c5c5c"}
TXT = {"lobe": _style.HEAD["a2ll"], "weight": darker("#2f8a8a", 0.8), "diff": "#3d3d3d"}
HEADLINE = "The lobe layer removes false fixels; learned weighting and, less so, learned diffusivities recover weak crossings."


def effects(D):
    E = {}
    for k in MET:
        for f in COMP:
            e = F.effect(D, f, k)
            d = e["d"]
            n_worse = int((d > 0).sum() if SIGN[k] < 0 else (d < 0).sum())
            E[f"{f}|{k}"] = {"mean": e["mean"], "sd": e["sd"], "ci95": e["ci95"], "n_better": e["n_better"],
                             "n_worse": n_worse, "n": e["n"], "d_per_subject": [float(x) for x in d],
                             "plotted_improvement_mean": SIGN[k] * e["mean"],
                             "plotted_improvement_ci95": sorted(SIGN[k] * np.array(e["ci95"])).copy(),
                             "_d": d}
            E[f"{f}|{k}"]["plotted_improvement_ci95"] = [float(v) for v in E[f"{f}|{k}"]["plotted_improvement_ci95"]]
    return E


def sty(ax):
    ax.tick_params(length=2, width=0.5, pad=1.5, colors=GREY)
    for s in ("left", "bottom"):
        ax.spines[s].set_linewidth(0.5)
        ax.spines[s].set_color(_style.HAIR)
    ax.grid(axis="y", alpha=0.25, lw=0.4)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUTD / f"{name}.{ext}", dpi=200)
    plt.close(fig)


def ufmt(v):
    s = f"{v:+.3f}"
    if s.endswith("0"):
        s = s[:-1]
    return s.replace("-", "−")


# ---------------------------------------------------------------- mock 1: up = better bars
def bars(E):
    fig = plt.figure(figsize=(F.W_IN, 2.6))
    gs = fig.add_gridspec(1, 4, left=0.085, right=0.995, top=0.75, bottom=0.245, wspace=0.42)
    ttl = {"false": ("(a) Fewer false fixels ↑", "−Δ false fixels / WM voxel"),
           "full_all": ("(b) Area, all weak ↑", "frontier area, full ref."),
           "cons_mid": ("(c) Area, 45–60° ↑", "frontier area, reliable ref."),
           "full_wide": ("(d) Area, ≥60° ↑", "frontier area, full ref.")}
    rng = np.random.default_rng(0)
    axes = []
    for j, k in enumerate(MET):
        ax = fig.add_subplot(gs[0, j])
        axes.append(ax)
        vals = []
        for i, f in enumerate(COMP):
            e = E[f"{f}|{k}"]
            d = SIGN[k] * e["_d"]
            m, (lo, hi) = e["plotted_improvement_mean"], e["plotted_improvement_ci95"]
            ax.bar(i, m, width=0.62, color=BAR[f], alpha=0.85, zorder=2, lw=0)
            ax.plot(i + rng.uniform(-0.17, 0.17, len(d)), d, "o", ms=2.0, mfc="white", mec=darker(BAR[f], 0.6), mew=0.45,
                    zorder=3)
            ax.plot([i, i], [lo, hi], color="#222", lw=0.7, zorder=4, solid_capstyle="butt")
            ax.plot([i - 0.07, i + 0.07], [lo] * 2, color="#222", lw=0.7, zorder=4)
            ax.plot([i - 0.07, i + 0.07], [hi] * 2, color="#222", lw=0.7, zorder=4)
            vals += [d.min(), d.max(), lo, hi, 0.0]
        lo_all, hi_all = min(vals), max(vals)
        span = hi_all - lo_all
        ax.set_ylim(lo_all - (0.20 * span if lo_all < 0 else 0.04 * span), hi_all + 0.20 * span)
        pad = 0.035 * (ax.get_ylim()[1] - ax.get_ylim()[0])
        for i, f in enumerate(COMP):
            e = E[f"{f}|{k}"]
            d = SIGN[k] * e["_d"]
            m, (lo, hi) = e["plotted_improvement_mean"], e["plotted_improvement_ci95"]
            worse = m < 0
            y = (min(d.min(), lo) - pad) if worse else (max(d.max(), hi) + pad)
            ax.text(i, y, f"{e['n_better']}/10", ha="center", va="top" if worse else "bottom", fontsize=FSS,
                    color=ERR if worse else GREY)
        ax.axhline(0, color="#333", lw=0.6, zorder=1)
        ax.set_xlim(-0.55, 2.55)
        ax.set_xticks(range(3), ["Lobe layer", "\nWeighting", "$D_1$, $D_2$"])
        for t, f in zip(ax.get_xticklabels(), COMP):
            t.set_color(TXT[f])
        ax.tick_params(axis="x", length=0, pad=3)
        ax.yaxis.set_major_locator(_mpl.ticker.MaxNLocator(4))
        ax.yaxis.set_major_formatter(_mpl.ticker.FuncFormatter(lambda v, _: "0" if abs(v) < 1e-12 else ufmt(v)))
        sty(ax)
        ax.set_title(ttl[k][0], loc="left", fontsize=FS, color=ERR if k == "false" else "black", pad=11)
        ax.text(0.0, 1.015, ttl[k][1], transform=ax.transAxes, ha="left", va="bottom", fontsize=FSS, color=GREY)
    fig.text(0.012, 0.50, "improvement (paired Δ)  ↑ better", rotation=90, ha="left", va="center", fontsize=FS, color=GREY)
    fig.text(0.012, 0.975, HEADLINE, ha="left", va="top", fontsize=FS + 0.2, fontweight="bold")
    fig.text(0.012, 0.015, "Paired Δ = LobeINR minus the variant without the component, 10 held-out subjects; false fixels "
             "sign-flipped, so up = better.\nDots: subjects;  bar: mean;  line: 95% CI;  n/10: subjects better "
             "(orange: mean worse).", ha="left", va="bottom", fontsize=FSS, color=GREY, linespacing=1.3)
    save(fig, "bars")


# ---------------------------------------------------------------- mock 2: colour-coded table
def table(E):
    fig = plt.figure(figsize=(F.W_IN, 2.15))
    ax = fig.add_axes([0.335, 0.13, 0.66, 0.58])
    ax.set_xlim(0, 4)
    ax.set_ylim(3, 0)
    ax.axis("off")
    for i, f in enumerate(COMP):
        for j, k in enumerate(MET):
            e = E[f"{f}|{k}"]
            better, worse = e["n_better"] >= 9, e["n_worse"] >= 9
            fc = "#dbe8f5" if better else ("#fbe3cf" if worse else "white")
            ax.add_patch(Rectangle((j + 0.025, i + 0.04), 0.95, 0.92, fc=fc, ec="#d5dade", lw=0.5))
            tc = "#1f3a5f" if better else ("#a3460a" if worse else "#444")
            ax.text(j + 0.5, i + 0.40, F.fmt(e["mean"]), ha="center", va="center", fontsize=FS + 0.6, color=tc)
            ax.text(j + 0.5, i + 0.73, f"{e['n_better']}/10 better", ha="center", va="center", fontsize=FSS, color=GREY)
    heads = [("False fixels ↓", "per WM voxel", ERR), ("Area, all weak ↑", "full ref.", "black"),
             ("Area, 45–60° ↑", "reliable ref.", "black"), ("Area, ≥60° ↑", "full ref.", "black")]
    for j, (h, s, c) in enumerate(heads):
        ax.text(j + 0.5, -0.30, h, ha="center", va="bottom", fontsize=FS, color=c)
        if s:
            ax.text(j + 0.5, -0.06, s, ha="center", va="bottom", fontsize=FSS, color=GREY)
    rl = {"lobe": ("Lobe layer", "removes false fixels"),
          "weight": ("Learned weighting", "recovers weak crossings, adds false fixels"),
          "diff": ("Learned $D_1$, $D_2$", "more 45–60° crossings, more false fixels")}
    tr = _mpl.transforms.blended_transform_factory(fig.transFigure, ax.transData)
    for i, f in enumerate(COMP):
        fig.text(0.012, i + 0.36, rl[f][0], transform=tr, ha="left", va="center", fontsize=FS, fontweight="bold", color=TXT[f])
        fig.text(0.012, i + 0.68, rl[f][1], transform=tr, ha="left", va="center", fontsize=FSS, color=GREY)
    fig.text(0.012, 0.97, HEADLINE, ha="left", va="top", fontsize=FS + 0.2, fontweight="bold")
    fig.text(0.012, 0.025, "Mean paired Δ, LobeINR minus the variant without the component (10 held-out subjects).  "
             "Blue: better in ≥ 9/10;  orange: worse in ≥ 9/10.", ha="left", va="bottom", fontsize=FSS - 0.1, color=GREY)
    save(fig, "table")


def main():
    subs, C, D = F.load()
    E = effects(D)
    bars(E)
    table(E)
    out = {"subjects": subs, "band": F.BAND, "default_threshold": 0.1,
           "contrast": {"lobe": "a2 - a2ll", "weight": "a2 - r2b", "diff": "a2 - a2_fixiso"},
           "metrics": {"false": "false fixels / WM voxel (lower better)", "full_all": "frontier area, all weak, full ref.",
                       "cons_mid": "frontier area, 45-60 deg, reliable ref.", "full_wide": "frontier area, >=60 deg, full ref."},
           "ci": "mean +/- t(0.975, 9) * sd / sqrt(10)",
           "effects": {k: {kk: vv for kk, vv in v.items() if kk != "_d"} for k, v in E.items()}}
    (OUTD / "fig8_c2.json").write_text(json.dumps(out, indent=1))
    ref = json.loads((OUTD.parent / "fig8_simple" / "fig8_simple.json").read_text())["option3"]
    for k, v in E.items():
        r = ref.get(k)
        chk = "" if r is None else ("match" if abs(r["mean"] - v["mean"]) < 1e-12 and r["n_better"] == v["n_better"] else "DIFF")
        print(f"{k:16s} mean {v['mean']:+.4f} sd {v['sd']:.4f} CI [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] "
              f"better {v['n_better']}/10 worse {v['n_worse']}/10  {chk}")


if __name__ == "__main__":
    main()
