"""MOCK (2026-12-09): Fig 11 as absolute values, styled like Fig 3 (fig_quant3_abs6c.py).
Per held-out subject and TractSeg category: mean TDI Dice over the category's bundles (results/<S>/sp6/<m>/tracto_final.json,
tdi_dice_per_bundle; bundle set and SHOREPred subjects exactly as fig_bundles_nonodf.py). Box = IQR, median line, whiskers
to the extreme subjects within 1.5 IQR, subject dots, white mean marker, Ours column shaded.
No significance stars: numbers.tex has no per-category tests (only per-bundle A2 vs INR), so none are drawn.
Variant a: one panel per category, own y-axis each. Variant b: one panel, categories on x, shared y-axis.
Usage: fig_bundles_abs.py  -> $FIG_OUT/fig11_abs_{a,b}.{pdf,png}, fig11_abs.json (paper: variant b)
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

PLOTS = Path(__file__).resolve().parent
sys.path.insert(0, str(PLOTS / "fig12"))
sys.path.insert(0, str(PLOTS))
import fig_quant3_a2 as Q  # noqa: E402
from fig_quant3_a2 import FS, QCOL, edge, plt, style  # noqa: E402
from fig_quant3_abs import HILITE  # noqa: E402
import heros_nonodf as H  # noqa: E402  (font only; common.save is not used here)
from matplotlib.patches import Patch  # noqa: E402

plt.rcParams.update(dict(H.RC, **{"font.size": FS}))
OUT = Path(os.environ["FIG_OUT"])
MP = Q.MP
REF = "a2"
ORDER = ["msmt_csd", "nesh", "shorepred", "inr_msmtcsd", "a2ll", "r2b", "a2"]
TICK = {"msmt_csd": "MSMT", "nesh": "NeSH", "shorepred": "SP", "inr_msmtcsd": "INR", "a2ll": "−LL", "r2b": "Fixed", "a2": "Ours"}
LAB = {"msmt_csd": "MSMT-CSD (MSMT)", "nesh": "NeSH", "shorepred": "SHOREPred (SP)", "inr_msmtcsd": "INR-MSMT-CSD (INR)",
       "a2ll": "LobeINR − lobe layer (−LL)", "r2b": "LobeINR (fixed)", "a2": "LobeINR (Ours)"}
SP_TRAIN = {"hcp_sub111312", "hcp_sub125525"}
CATS = ["Association", "Commissural", "Limbic", "Projection", "Cerebellar"]
TITLE_FS = 7.6
HW = 0.38


def category(b):   # fig_bundles.category
    if b.startswith(("CC", "CA")):
        return "Commissural"
    if b.startswith(("AF", "SLF", "ILF", "IFO", "UF", "MLF")):
        return "Association"
    if b.startswith(("CG", "FX")):
        return "Limbic"
    if b.startswith(("ICP", "MCP", "SCP")):
        return "Cerebellar"
    return "Projection"


def tdi(S, m):
    p = MP / "results" / S / "sp6" / m / "tracto_final.json"
    return json.loads(p.read_text())["tdi_dice_per_bundle"] if p.exists() else None


def load():
    subs = Q.subjects("heldout")
    D = {m: {S: tdi(S, m) for S in subs} for m in ORDER}
    msubs = {m: [S for S in subs if D[m][S] is not None and not (m == "shorepred" and S in SP_TRAIN)] for m in ORDER}
    bset = sorted(set.intersection(*[{k for k, v in D[REF][S].items() if v is not None} for S in subs]),
                  key=lambda b: (CATS.index(category(b)), b))
    cats = [c for c in CATS if any(category(b) == c for b in bset)]
    V = {c: {m: {S: float(np.mean([D[m][S][b] for b in bset if category(b) == c])) for S in msubs[m]} for m in ORDER} for c in cats}
    nb = {c: sum(category(b) == c for b in bset) for c in cats}
    return subs, msubs, cats, nb, V


def box(ax, x, v, c, ours, jit, hw=HW, dot=1.9):
    q25, q50, q75 = np.percentile(v, [25, 50, 75])
    iqr = q75 - q25
    wlo, whi = v[v >= q25 - 1.5 * iqr].min(), v[v <= q75 + 1.5 * iqr].max()
    ec, lw = (edge(c, 0.45), 1.2) if ours else (edge(c), 0.7)
    ax.add_patch(plt.Rectangle((x - hw, q25), 2 * hw, q75 - q25, fc=c, ec=ec, lw=lw, alpha=0.85, zorder=3))
    ax.plot([x - hw, x + hw], [q50] * 2, color=edge(c, 0.45), lw=1.1, zorder=4)
    ax.plot([x, x], [wlo, q25], color=ec, lw=lw, zorder=2); ax.plot([x, x], [q75, whi], color=ec, lw=lw, zorder=2)
    for y in (wlo, whi):
        ax.plot([x - 0.4 * hw, x + 0.4 * hw], [y, y], color=ec, lw=lw, zorder=2)
    ax.plot(x + jit, v, "o", ls="none", ms=dot, mfc=edge(c, 0.55), mec="none", alpha=0.9, zorder=5)
    ax.plot([x], [v.mean()], "o", ms=3.0, mfc="white", mec="#222", mew=0.5, zorder=6)


def legend(fig, nsub, nall, ncol=4, y=0.0):
    rows = int(np.ceil(len(ORDER) / ncol))
    idx = [r * ncol + k for k in range(ncol) for r in range(rows) if r * ncol + k < len(ORDER)]   # fill row by row
    hs = [Patch(fc=QCOL[m], ec=edge(QCOL[m], 0.45) if m == REF else edge(QCOL[m]), lw=1.2 if m == REF else 0.7) for m in ORDER]
    lab = [LAB[m] + (f", n={nsub[m]}" if nsub[m] < nall else "") for m in ORDER]
    fig.legend(handles=[hs[i] for i in idx], labels=[lab[i] for i in idx], loc="lower center", ncol=ncol, fontsize=FS, frameon=False,
               handletextpad=0.4, columnspacing=1.0, bbox_to_anchor=(0.5, y))


def variant_a(subs, msubs, cats, nb, V, jit):
    fig, axs = plt.subplots(1, len(cats), figsize=(6.0, 2.45), gridspec_kw=dict(wspace=0.36))
    fig.subplots_adjust(left=0.065, right=0.995, top=0.92, bottom=0.33)
    xs = np.arange(len(ORDER))
    for ax, c in zip(axs, cats):
        ax.axvspan(len(ORDER) - 1.5, len(ORDER) - 0.5, color=HILITE, zorder=0, lw=0)
        allv = np.concatenate([list(V[c][m].values()) for m in ORDER])
        lo, hi = allv.min(), allv.max(); r = hi - lo
        ax.set_ylim(lo - 0.06 * r, hi + 0.06 * r)
        for k, m in enumerate(ORDER):
            sj = list(V[c][m])
            box(ax, k, np.array([V[c][m][s] for s in sj]), QCOL[m], m == REF, np.array([jit[s] for s in sj]))
        ax.set_xlim(-0.6, len(ORDER) - 0.4)
        ax.set_xticks(xs, [TICK[m] for m in ORDER], fontsize=FS, rotation=90, ha="right", va="center", rotation_mode="anchor")
        ax.get_xticklabels()[-1].set_fontweight("bold")
        ax.tick_params(axis="x", length=1.5, pad=1)
        ax.set_title(f"{c} ({nb[c]}) ↑", loc="left", fontsize=TITLE_FS, color="black", pad=3)
        style(ax)
        ax.yaxis.set_major_locator(plt.MaxNLocator(4, steps=[1, 2, 5, 10]))
        ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.2f"))
    axs[0].set_ylabel("mean bundle Dice", fontsize=FS, labelpad=1)
    legend(fig, {m: len(msubs[m]) for m in ORDER}, len(subs))
    return fig


def variant_b(subs, msubs, cats, nb, V, jit):
    fig, ax = plt.subplots(figsize=(6.0, 2.2))
    fig.subplots_adjust(left=0.075, right=0.995, top=0.97, bottom=0.27)
    n = len(ORDER); gap = 1.6; step = 1.0
    hw = 0.36
    centers = []
    for j, c in enumerate(cats):
        x0 = j * (n * step + gap)
        ax.axvspan(x0 + (n - 1) * step - 0.5, x0 + (n - 1) * step + 0.5, color=HILITE, zorder=0, lw=0)
        for k, m in enumerate(ORDER):
            sj = list(V[c][m])
            box(ax, x0 + k * step, np.array([V[c][m][s] for s in sj]), QCOL[m], m == REF, 0.6 * np.array([jit[s] for s in sj]),
                hw=hw, dot=1.4)
        centers.append(x0 + (n - 1) * step / 2)
        if j:
            ax.axvline(x0 - gap / 2 - 0.0 * step - 0.5 * step + 0.5 * step, color="#d6dbdf", lw=0.5, zorder=0)
    ax.set_xlim(-0.7, (len(cats) - 1) * (n * step + gap) + (n - 1) * step + 0.7)
    ax.set_xticks(centers, [f"{c} ({nb[c]})" for c in cats], fontsize=FS + 0.6, color="black")
    ax.tick_params(axis="x", length=0, pad=3)
    ax.set_ylabel("mean bundle Dice ↑", fontsize=FS, labelpad=1)
    style(ax)
    ax.yaxis.set_major_locator(plt.MultipleLocator(0.1))
    ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.1f"))
    legend(fig, {m: len(msubs[m]) for m in ORDER}, len(subs))
    return fig


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    subs, msubs, cats, nb, V = load()
    order_s = np.random.default_rng(0).permutation(len(subs))
    jit = {s: float(x) for s, x in zip(subs, np.linspace(-0.22, 0.22, len(subs))[order_s])}
    info = {"note": "MOCK, unofficial plotted values: per-subject mean TDI Dice over the category's bundles", "n_bundles": nb,
            "n_subjects": {m: len(msubs[m]) for m in ORDER}, "stars": "none (no per-category tests in numbers.tex)", "per_category": {}}
    for c in cats:
        for m in ORDER:
            v = np.array(list(V[c][m].values()))
            info["per_category"].setdefault(c, {})[m] = {"n": len(v), "mean": float(v.mean()), "median": float(np.median(v)),
                                                        "min": float(v.min()), "max": float(v.max())}
        a2 = V[c][REF]
        info["per_category"][c]["ours_higher_count"] = {m: f"{sum(a2[s] > V[c][m][s] for s in V[c][m])}/{len(V[c][m])}" for m in ORDER if m != REF}
    for tag, fn in (("a", variant_a), ("b", variant_b)):
        fig = fn(subs, msubs, cats, nb, V, jit)
        fig.savefig(OUT / f"fig11_abs_{tag}.pdf", bbox_inches="tight")
        fig.savefig(OUT / f"fig11_abs_{tag}.png", bbox_inches="tight", dpi=200)
        if tag == "a":
            fig.canvas.draw()
            rr = fig.canvas.get_renderer()
            for ax in fig.axes:
                t = ax._left_title
                print("title", t.get_text(), "overhang px", round(t.get_window_extent(rr).x1 - ax.get_window_extent(rr).x1, 1))
        plt.close(fig)
        print("wrote", OUT / f"fig11_abs_{tag}.png")
    (OUT / "fig11_abs.json").write_text(json.dumps(info, indent=1))
    for c in cats:
        print(c, nb[c], {TICK[m]: round(info["per_category"][c][m]["mean"], 3) for m in ORDER},
              "Ours>m:", {TICK[m]: v for m, v in info["per_category"][c]["ours_higher_count"].items()})


if __name__ == "__main__":
    main()
