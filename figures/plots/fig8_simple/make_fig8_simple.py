"""MOCKS of Figure 8 (ablation), three simpler options. Same data and loading as plots/fig_ablation_d12.py
(AN.curves / AN.area, band 0.30-0.55, 10 held-out subjects); false fixels = wm_false at the default threshold 0.1
(the curve's dot). Writes only next to this script: option1/2/3 .png/.pdf and fig8_simple.json.
Contrasts (LobeINR minus the variant without the component): lobe layer a2 - a2ll; weighting a2 - r2b;
diffusivities a2 - a2_fixiso.
"""
import json
import sys
from pathlib import Path

import numpy as np

PLOTS = Path(__file__).resolve().parents[1]
OUTD = Path(__file__).resolve().parent
sys.path.insert(0, str(PLOTS / "fig12"))
sys.path.insert(0, str(PLOTS))
import analyze as AN  # noqa: E402
import style as _style  # noqa: E402
from style import GREY, darker  # noqa: E402
from common import plt, subjects  # noqa: E402
import matplotlib as _mpl  # noqa: E402
from matplotlib import font_manager as _fm  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

for _f in ("texgyreheros-regular.otf", "texgyreheros-bold.otf"):
    _fm.fontManager.addfont(str(PLOTS / "fonts" / _f))
FS, FSS = 7.0, 6.6
_mpl.rcParams.update({"font.size": FS, "xtick.labelsize": FSS, "ytick.labelsize": FSS, "legend.fontsize": FSS,
                      "axes.titlesize": FS, "axes.labelsize": FS, "font.family": "sans-serif",
                      "font.sans-serif": ["TeX Gyre Heros", "Nimbus Sans", "DejaVu Sans"], "pdf.fonttype": 42,
                      "mathtext.fontset": "custom", "mathtext.rm": "TeX Gyre Heros", "mathtext.it": "TeX Gyre Heros:italic",
                      "axes.spines.top": False, "axes.spines.right": False})
W_IN = 6.0
BAND = (0.30, 0.55)
K_DEF = AN.THR.index(0.1)
T975_9 = 2.2622
ERR = _style.ERROR
V = {"a2": ("mine", "a2"), "a2ll": ("mine", "a2ll"), "r2b": ("paper", "r2b"), "tw40": ("paper", "tw40"), "fix": ("mine", "a2_fixiso")}
COL = {"a2": _style.METHOD["a2"], "a2ll": _style.METHOD["a2ll"], "r2b": _style.METHOD["fixed"], "tw40": _style.METHOD["fixedll"],
       "fix": "#5c5c5c"}
LAB = {"a2": "LobeINR", "a2ll": "LobeINR − lobe layer", "r2b": "LobeINR (fixed)", "tw40": "LobeINR (fixed) − lobe layer",
       "fix": "LobeINR, fixed $D_1$, $D_2$"}
# factor: (short name, ablated variant, factor colour, text colour)
FACT = {"lobe": ("Lobe layer", "a2ll", COL["a2ll"], _style.HEAD["a2ll"]),
        "weight": ("Learned weighting", "r2b", COL["r2b"], darker(COL["r2b"], 0.8)),
        "diff": ("Learned $D_1$, $D_2$", "fix", COL["fix"], "#3d3d3d")}
METRICS = {"false": ("False fixels / WM voxel", True), "full_all": ("Weak, all (full ref.)", False),
           "cons_mid": ("45–60°, reliable ref.", False), "full_wide": ("≥60° (full ref.)", False)}
MKEY = {"full_all": ("full", "weak all"), "cons_mid": ("cons", "weak 45-60"), "full_wide": ("full", "weak >=60")}


def load():
    subs = subjects("heldout")
    C = {m: {s: AN.curves("S1", s, *V[m]) for s in subs} for m in V}
    D = {m: {"false": np.array([C[m][s]["full"]["x"][K_DEF] for s in subs])} for m in V}
    for m in V:
        for k, (r, c) in MKEY.items():
            D[m][k] = np.array([AN.area(C[m][s][r], c, BAND) for s in subs])
    return subs, C, D


def effect(D, f, k):
    a, b = D["a2"][k], D[FACT[f][1]][k]
    d = a - b
    lower_better = METRICS[k][1]
    nbetter = int((d < 0).sum() if lower_better else (d > 0).sum())
    hw = T975_9 * d.std(ddof=1) / np.sqrt(len(d))
    return {"d": d, "mean": float(d.mean()), "sd": float(d.std(ddof=1)), "ci95": [float(d.mean() - hw), float(d.mean() + hw)],
            "n_better": nbetter, "n": len(d)}


def sty(ax, grid="y"):
    ax.tick_params(length=2, width=0.5, pad=1.5, colors=GREY)
    for s in ("left", "bottom"):
        ax.spines[s].set_linewidth(0.5)
        ax.spines[s].set_color(_style.HAIR)
    if grid:
        ax.grid(axis=grid, alpha=0.25, lw=0.4)


def fmt(v, nd=3):
    s = f"{v:+.{nd}f}"
    return s.replace("-", "−")


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUTD / f"{name}.{ext}", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- option 1: one message per panel, paired slopes
def option1(D, info):
    fig = plt.figure(figsize=(W_IN, 2.6))
    gs = fig.add_gridspec(1, 3, left=0.06, right=0.99, top=0.70, bottom=0.10, wspace=0.34)
    panels = [("lobe", ["(a) Lobe layer removes", "false fixels"], "LobeINR − lobe layer vs LobeINR"),
              ("weight", ["(b) Learned weighting recovers", "weak 45–60° crossings"], "LobeINR (fixed) vs LobeINR"),
              ("diff", ["(c) Learned $D_1$, $D_2$: more 45–60°", "crossings, more false fixels"], "LobeINR, fixed $D_1$, $D_2$ vs LobeINR")]
    ticks = {"lobe": ("off", "on"), "weight": ("fixed", "learned"), "diff": ("fixed", "learned")}
    lims = {}
    for k in ("false", "cons_mid"):
        allv = np.concatenate([D[m][k] for m in ("a2", "a2ll", "r2b", "fix")])
        lo, hi = allv.min(), allv.max()
        lims[k] = (lo - 0.06 * (hi - lo), hi + 0.50 * (hi - lo))
    focus = {"lobe": "false", "weight": "cons_mid", "diff": "cons_mid"}
    info["option1"] = {}
    for j, (f, t, sub_t) in enumerate(panels):
        sub = gs[0, j].subgridspec(1, 2, wspace=0.5)
        abl = FACT[f][1]
        for i, k in enumerate(("false", "cons_mid")):
            ax = fig.add_subplot(sub[0, i])
            if focus[f] == k:
                ax.axvspan(-0.5, 1.5, color="#e8eef5", lw=0, zorder=0)
            lo, hi = D[abl][k], D["a2"][k]
            for a, b in zip(lo, hi):
                ax.plot([0, 1], [a, b], color="#c3cad0", lw=0.5, zorder=1)
            ax.plot(np.zeros_like(lo), lo, "o", ms=2.3, mfc=COL[abl], mec="none", alpha=0.8, zorder=2)
            ax.plot(np.ones_like(hi), hi, "o", ms=2.3, mfc=COL["a2"], mec="none", alpha=0.8, zorder=2)
            ax.plot([0, 1], [lo.mean(), hi.mean()], color="#222", lw=1.1, zorder=3)
            for x, v, m in ((0, lo.mean(), abl), (1, hi.mean(), "a2")):
                ax.plot([x], [v], "o", ms=4.2, mfc="white", mec=darker(COL[m], 0.6), mew=0.9, zorder=4)
            e = effect(D, f, k)
            nhigh = int((e["d"] > 0).sum())
            word, cnt = ("lower", e["n"] - nhigh) if e["mean"] < 0 else ("higher", nhigh)
            better, worse = e["n_better"] >= 9, e["n_better"] <= 1
            col = ERR if (worse and k == "false") else (_style.NAVY if better else GREY)
            ax.text(0.5, 0.975, f"Δ {fmt(e['mean'])}\n{cnt}/10 {word}", transform=ax.transAxes, ha="center", va="top",
                    fontsize=FSS, color=col, linespacing=1.1)
            ax.set_xlim(-0.5, 1.5)
            ax.set_ylim(*lims[k])
            ax.yaxis.set_major_locator(_mpl.ticker.MaxNLocator(4))
            ax.set_xticks([0, 1], ticks[f])
            ax.tick_params(axis="x", length=0, pad=2)
            mt = "False fixels ↓" if k == "false" else "45–60° area ↑"
            ax.set_title(mt, fontsize=FSS, color=ERR if k == "false" else "#333", pad=2)
            sty(ax)
            info["option1"][f"{f}|{k}"] = {kk: vv for kk, vv in e.items() if kk != "d"}
        x0 = fig.axes[-2].get_position().x0 - 0.045
        fig.text(x0, 0.975, t[0], ha="left", va="top", fontsize=FS + 0.2, color="black", fontweight="bold")
        fig.text(x0, 0.918, t[1], ha="left", va="top", fontsize=FS + 0.2, color="black", fontweight="bold")
        fig.text(x0, 0.855, sub_t, ha="left", va="top", fontsize=FSS, color=GREY)
    save(fig, "option1")


# ---------------------------------------------------------------- option 2: one curve panel + compact effect table
def option2(C, D, subs, info):
    fig = plt.figure(figsize=(W_IN, 2.55))
    ax = fig.add_axes([0.07, 0.16, 0.235, 0.71])
    ax.axvspan(*BAND, color="#e8ecef", lw=0, zorder=0)
    order = ("r2b", "fix", "a2ll", "a2")
    LS = {"a2": "-", "a2ll": "--", "r2b": "-", "fix": "-."}
    ends = {}
    for m in order:
        cs = [C[m][s]["cons"] for s in subs]
        x, y = np.mean([c["x"] for c in cs], 0), np.mean([c["weak 45-60"] for c in cs], 0)
        ax.plot(x, y, LS[m], color=COL[m], lw=1.6 if m == "a2" else 1.1, zorder=5 if m == "a2" else 3)
        ax.plot(x[K_DEF], y[K_DEF], "o", ms=3.2, color=COL[m], mec=darker(COL[m]), mew=0.5, zorder=6)
        o = np.argsort(x)
        ends[m] = float(np.interp(0.8, x[o], y[o]))
    ax.set_xlim(0.1, 0.8)
    ax.set_xticks([0.2, 0.4, 0.6, 0.8])
    ax.set_ylim(0, 0.27)
    ax.set_xlabel("false fixels / WM voxel", color=GREY, labelpad=1)
    ax.set_ylabel("weak 45–60° recall (reliable ref.)", color=GREY, labelpad=1)
    sty(ax)
    # direct labels, spread to a minimum gap
    ys = sorted(ends.items(), key=lambda kv: kv[1])
    pos, gap = [], 0.021
    for m, y in ys:
        pos.append([m, max(y, pos[-1][1] + gap) if pos else y])
    top = 0.268
    if pos[-1][1] > top:
        sh = pos[-1][1] - top
        for p in pos:
            p[1] -= sh
        for i in range(len(pos) - 2, -1, -1):
            pos[i][1] = min(pos[i][1], pos[i + 1][1] - gap)
    short = {"a2": "LobeINR", "a2ll": "LobeINR − lobe layer", "r2b": "LobeINR (fixed)", "fix": "LobeINR, fixed $D_1$, $D_2$"}
    for m, y in pos:
        ax.annotate(short[m], xy=(0.8, ends[m]), xytext=(0.835, y), textcoords="data", ha="left", va="center", fontsize=FSS,
                    color=_style.HEAD.get(m, darker(COL[m], 0.8)) if m in ("a2", "a2ll") else darker(COL[m], 0.85),
                    arrowprops=dict(arrowstyle="-", lw=0.4, color="#9aa3aa", shrinkA=0, shrinkB=1), annotation_clip=False)
    fig.text(0.012, 0.975, "(a) Learned weighting lifts 45–60° recall", ha="left", va="top",
             fontsize=FS + 0.2, fontweight="bold")

    # (b) effect table
    tx0, tx1, ty0, ty1 = 0.715, 0.995, 0.16, 0.71
    tab = fig.add_axes([tx0, ty0, tx1 - tx0, ty1 - ty0])
    tab.set_xlim(0, 4)
    tab.set_ylim(3, 0)
    tab.axis("off")
    cols = ["false", "full_all", "cons_mid", "full_wide"]
    info["option2"] = {}
    for i, f in enumerate(("lobe", "weight", "diff")):
        for j, k in enumerate(cols):
            e = effect(D, f, k)
            fc = "#cfe0f1" if e["n_better"] >= 9 else ("#f3dcc8" if e["n_better"] <= 1 else "white")
            tab.add_patch(Rectangle((j + 0.04, i + 0.05), 0.92, 0.9, fc=fc, ec="#d5dade", lw=0.5))
            tc = "#1f3a5f" if e["n_better"] >= 9 else ("#8a4a1a" if e["n_better"] <= 1 else "#555")
            tab.text(j + 0.5, i + 0.40, fmt(e["mean"]), ha="center", va="center", fontsize=FS, color=tc)
            tab.text(j + 0.5, i + 0.72, f"{e['n_better']}/10", ha="center", va="center", fontsize=FSS - 0.1, color=GREY)
            info["option2"][f"{f}|{k}"] = {kk: vv for kk, vv in e.items() if kk not in ("d",)}
    heads = ["False\nfixels ↓", "Weak,\nall ↑", "45–60°,\nrel. ↑", "≥60° ↑"]
    for j, h in enumerate(heads):
        tab.text(j + 0.5, -0.12, h, ha="center", va="bottom", fontsize=FSS, color=ERR if j == 0 else "#333", linespacing=1.0)
    tab.plot([1.06, 3.94], [-0.62] * 2, color="#9aa3aa", lw=0.5, clip_on=False)
    tab.text(2.5, -0.66, "frontier area", ha="center", va="bottom", fontsize=FSS, color=GREY)
    rl = {"lobe": "Lobe layer", "weight": "Learned weighting", "diff": "Learned $D_1$, $D_2$"}
    for i, f in enumerate(("lobe", "weight", "diff")):
        tab.text(-0.08, i + 0.5, rl[f], ha="right", va="center", fontsize=FSS, color=FACT[f][3], linespacing=1.1,
                 fontweight="bold")
    fig.text(0.555, 0.975, "(b) Change from adding each component", ha="left", va="top",
             fontsize=FS + 0.2, fontweight="bold")
    fig.text(0.995, 0.035, "mean paired Δ, subjects better;  blue / orange: better / worse in ≥ 9 of 10", ha="right", va="bottom",
             fontsize=FSS, color=GREY)
    save(fig, "option2")


# ---------------------------------------------------------------- option 3: effect-only forest + tiny weights panel
def option3(D, subs, info):
    fig = plt.figure(figsize=(W_IN, 2.45))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 0.72], left=0.235, right=0.995, top=0.80, bottom=0.25, wspace=0.2)
    cols = [("false", "(a) False fixels / WM voxel", "fewer"), ("full_all", "(b) Area, all weak", "more"),
            ("cons_mid", "(c) Area, 45–60°, rel.", "more")]
    YS = {"lobe": 0, "weight": 1, "diff": 2}
    rng = np.random.default_rng(0)
    info["option3"] = {}
    axes = []
    for j, (k, ttl, word) in enumerate(cols):
        ax = fig.add_subplot(gs[0, j])
        axes.append(ax)
        ax.axvline(0, color="#333", lw=0.6, zorder=1)
        for f, y in YS.items():
            e = effect(D, f, k)
            col = FACT[f][2]
            ax.plot(e["d"], y + rng.uniform(-0.17, 0.17, len(e["d"])), "o", ms=2.2, mfc=col, mec="none", alpha=0.35, zorder=2)
            ax.plot(e["ci95"], [y, y], color=darker(col, 0.6), lw=1.3, solid_capstyle="butt", zorder=3)
            ax.plot([e["mean"]], [y], "D", ms=3.8, mfc=col, mec=darker(col, 0.5), mew=0.6, zorder=4)
            ax.text(e["mean"], y - 0.25, f"{e['n_better']}/10", ha="center", va="bottom", fontsize=FSS - 0.2, color=GREY,
                    bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none"), zorder=5)
            info["option3"][f"{f}|{k}"] = {kk: vv for kk, vv in e.items() if kk != "d"}
        if k == "false":
            ax.set_xlim(0.14, -0.06)
            ax.set_xticks([0.1, 0.05, 0, -0.05], ["+0.10", "+0.05", "0", "−0.05"])
        else:
            ax.set_xlim(-0.03, 0.115)
            ax.set_xticks([0, 0.05, 0.1], ["0", "+0.05", "+0.10"])
        ax.set_ylim(2.55, -0.62)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_title(ttl, loc="left", fontsize=FS, color=ERR if k == "false" else "black", pad=3)
        ax.set_xlabel("← worse      Δ      better →", color=GREY, labelpad=1, fontsize=FSS)
        sty(ax, grid="x")
    rl = {"lobe": ("Lobe layer", "removes false fixels"), "weight": ("Learned weighting", "recovers weak crossings"),
          "diff": ("Learned $D_1$, $D_2$", "more 45–60°, more false fixels")}
    tr = _mpl.transforms.blended_transform_factory(fig.transFigure, axes[0].transData)
    for f, y in YS.items():
        fig.text(0.012, y - 0.08, rl[f][0], transform=tr, ha="left", va="center", fontsize=FS, fontweight="bold", color=FACT[f][3])
        fig.text(0.012, y + 0.28, rl[f][1], transform=tr, ha="left", va="center", fontsize=FSS, color=GREY)
    fig.text(0.012, 0.975, "Lobe layer removes false fixels; learned weighting and, less so, learned $D_1$, $D_2$ recover weak crossings",
             ha="left", va="top", fontsize=FS + 0.2, color="black", fontweight="bold")
    fig.text(0.012, 0.022, "Paired change, LobeINR minus the variant without the component.  Dots: subjects;  diamond: mean ± 95% CI;"
             "  n/10: subjects better.", ha="left", va="bottom", fontsize=FSS, color=GREY)
    # (d) learned shell weights, tiny
    ax = fig.add_subplot(gs[0, 3])
    order = [3, 0, 1, 2]
    Wt = []
    for s in subs:
        js = json.loads((AN.MINE / s / "sp6" / "a2" / "metrics.json").read_text())["lsn"]
        assert js["epoch"] == 40
        Wt.append([js["w"][i] for i in order])
    Wt = np.array(Wt)
    mu = Wt.mean(0)
    ax.bar(range(4), mu, width=0.62, color=COL["a2"], alpha=0.9, zorder=2)
    for g in range(4):
        ax.plot(g + rng.uniform(-0.12, 0.12, len(Wt)), Wt[:, g], "o", ms=1.5, mfc="white", mec=darker(COL["a2"], 0.6),
                mew=0.35, zorder=3)
    ax.set_xticks(range(4), ["0", "1k", "2k", "3k"])
    ax.set_xlabel("$b$ (s/mm²)", color=GREY, labelpad=1, fontsize=FSS)
    ax.set_ylim(0, 3.3)
    ax.set_yticks([0, 1, 2, 3])
    ax.set_title("(d) Shell weight", loc="left", fontsize=FS, pad=3)
    sty(ax)
    ax.tick_params(axis="x", length=0)
    info["option3"]["weights_mean_b0_1000_2000_3000"] = mu.round(3).tolist()
    save(fig, "option3")


def main():
    subs, C, D = load()
    info = {"subjects": subs, "band": BAND, "default_threshold": 0.1,
            "false_mean": {m: float(D[m]["false"].mean()) for m in V},
            "area_mean": {m: {k: float(D[m][k].mean()) for k in MKEY} for m in V}}
    option1(D, info)
    option2(C, D, subs, info)
    option3(D, subs, info)
    (OUTD / "fig8_simple.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: info[k] for k in ("false_mean", "area_mean")}, indent=1))
    for k, v in info["option3"].items():
        if isinstance(v, dict):
            print(f"{k:22s} mean {v['mean']:+.4f} sd {v['sd']:.4f} CI [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] better {v['n_better']}/10")
    for k in ("weight|full_wide", "diff|full_wide", "lobe|full_wide"):
        v = info["option2"][k]
        print(f"{k:22s} mean {v['mean']:+.4f} sd {v['sd']:.4f} better {v['n_better']}/10")


if __name__ == "__main__":
    main()
