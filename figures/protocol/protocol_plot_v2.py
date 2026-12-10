"""Protocol plot v2: LobeINR and INR-MSMT-CSD as curves over 6-30 directions per shell, against MSMT-CSD.
Usage: python3 protocol_plot_v2.py <json> <outdir>"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import protocol_plot as P  # noqa: E402
from crossing import XS, crossing  # noqa: E402

FS, GREY, LW, MS = P.FS, P.GREY, P.LW, P.MS


def series(D, who, key):
    xs = [x for x in XS if f"{who} @{x}" in D and D[f"{who} @{x}"].get(key) is not None]
    return xs, [D[f"{who} @{x}"][key] for x in xs]


def curve(ax, D, who, key, kind):
    xs, ys = series(D, who, key)
    if kind == "csd":
        ax.plot(xs, ys, "-", color=P.CSD, lw=LW, zorder=3)
        ax.plot(xs, ys, "o", ms=MS - 1, mfc=P.CSD, mec=P.darker(P.CSD), mew=0.6, zorder=4)
    elif kind == "csd4":
        c = P.lighter(P.CSD)
        ax.plot(xs, ys, "--", color=c, lw=1.0, dashes=(3, 2), zorder=2)
        ax.plot(xs, ys, "o", ms=3.4, mfc="white", mec=P.darker(c, 0.85), mew=0.7, zorder=3)
    elif kind == "inr":
        ax.plot(xs, ys, "-", color=P.INR, lw=LW, zorder=5)
        ax.plot(xs, ys, "^", ms=MS - 0.6, mfc=P.INR_FILL, mec=P.darker(P.INR_FILL), mew=0.6, zorder=6)
    else:
        ax.plot(xs, ys, "-", color=P.OURS, lw=LW, zorder=7)
        ax.plot(xs, ys, "o", ms=MS - 0.4, mfc=P.OURS, mec="white", mew=0.8, zorder=8)
    return xs, ys


def n_guide(ax, D, key, sign, ylo, label=True):
    """Dotted line from LobeINR at 6 across to where MSMT-CSD reaches it, then down to the x axis."""
    v = D["A2 @6"][key]
    n = crossing(XS, [D[f"MSMT-CSD l8 @{x}"].get(key) for x in XS], v, sign)
    if not isinstance(n, float):
        return n
    ax.plot([6, n], [v, v], color=GREY, lw=0.6, ls=(0, (1.5, 1.5)), zorder=2)
    ax.plot([n, n], [ylo, v], color=GREY, lw=0.6, ls=(0, (1.5, 1.5)), zorder=2)
    ax.plot([n], [v], "o", ms=3.2, mfc="white", mec=GREY, mew=0.7, zorder=9)
    if label:
        ax.text(n + 0.5, ylo + 0.004, f"≈ {n:.0f}", color=GREY, fontsize=FS, ha="left", va="bottom")
    return n


def end_labels(ax, D, key, dy=(0, 0, 0)):
    for (who, txt, col, w), d in zip((("A2", "LobeINR", P.OURS, "bold"), ("INR-MSMT-CSD", "INR-MSMT-CSD", P.INR_TXT, "normal"),
                                      ("MSMT-CSD l8", "MSMT-CSD", P.CSD_TXT, "normal")), dy):
        xs, ys = series(D, who, key)
        ax.text(31.0, ys[-1] + d, txt, color=col, fontsize=FS, ha="left", va="center", weight=w)


def style(ax, fs=FS):
    P.style_ax(ax, fs)
    ax.set_xlim(4.5, 30.8)


def fig_a(D, out):
    key = "area full weak all"
    fig, ax = plt.subplots(figsize=(3.3, 2.1))
    fig.subplots_adjust(left=0.14, right=0.75, top=0.97, bottom=0.19)
    for who, kind in (("MSMT-CSD l8", "csd"), ("INR-MSMT-CSD", "inr"), ("A2", "ours")):
        curve(ax, D, who, key, kind)
    style(ax)
    ax.set_ylim(0.12, 0.56)
    ax.set_yticks([0.2, 0.3, 0.4, 0.5])
    n_guide(ax, D, key, 1, 0.12)
    end_labels(ax, D, key, dy=(0.012, -0.006, 0))
    ax.set_xlabel("directions per shell", fontsize=FS, color=GREY, labelpad=1.5)
    ax.set_ylabel("area, weak crossings ↑", fontsize=FS, color=GREY, labelpad=2)
    P.save(fig, out, "A2_protocol_main")


def fig_b(D, out):
    fig, axs = plt.subplots(1, 3, figsize=(6.3, 2.1))
    fig.subplots_adjust(left=0.065, right=0.99, top=0.80, bottom=0.2, wspace=0.3)
    panels = (("area full weak all", 1, "(a) Area, weak ↑", (0.12, 0.56), [0.2, 0.3, 0.4, 0.5]),
              ("wm_false", -1, "(b) False fixels / WM voxel ↓", (0.2, 1.0), [0.2, 0.4, 0.6, 0.8, 1.0]),
              ("area cons weak 45-60", 1, "(c) Area, 45–60°, reliable ↑", (0.10, 0.38), [0.1, 0.2, 0.3]))
    for ax, (key, sign, title, (lo, hi), ticks) in zip(axs, panels):
        for who, kind in (("MSMT-CSD l8", "csd"), ("INR-MSMT-CSD", "inr"), ("A2", "ours")):
            curve(ax, D, who, key, kind)
        style(ax)
        ax.set_ylim(lo, hi)
        ax.set_yticks(ticks)
        n_guide(ax, D, key, sign, lo)
        ax.set_title(title, loc="left", fontsize=FS, color=GREY, pad=3)
        ax.set_xlabel("directions per shell", fontsize=FS, color=GREY, labelpad=1.5)
    hs = [Line2D([], [], color=P.OURS, lw=LW, marker="o", ms=MS - 1, mfc=P.OURS, mec="white"),
          Line2D([], [], color=P.INR, lw=LW, marker="^", ms=MS - 1, mfc=P.INR_FILL, mec=P.darker(P.INR_FILL)),
          Line2D([], [], color=P.CSD, lw=LW, marker="o", ms=MS - 1, mfc=P.CSD, mec=P.darker(P.CSD))]
    fig.legend(hs, ["LobeINR", "INR-MSMT-CSD", "MSMT-CSD"], loc="upper center", ncol=3, fontsize=FS, frameon=False,
               labelcolor=GREY, bbox_to_anchor=(0.5, 1.0), handlelength=2.2)
    P.save(fig, out, "B2_protocol_three_panels")


def fig_c(D, out):
    fs = FS - 0.4
    fig, axs = plt.subplots(4, 4, figsize=(6.3, 6.9))
    fig.subplots_adjust(left=0.06, right=0.99, top=0.95, bottom=0.06, wspace=0.36, hspace=0.62)
    # lobe2_rec_weak (peak-extractor recall on the tracking fODF) is not a paper metric: 14 panels + legend
    mets = [m for m in P.METRICS if m[0] != "lobe2_rec_weak"]
    for k, (ax, (key, sign, title)) in enumerate(zip(axs.flat, mets)):
        ys = []
        for who, kind in (("MSMT-CSD l4", "csd4"), ("MSMT-CSD l8", "csd"), ("INR-MSMT-CSD", "inr"), ("A2", "ours")):
            ys += curve(ax, D, who, key, kind)[1]
        f = D["LobeINR fixed @6"][key]
        ax.plot([6], [f], "D", ms=MS - 2.2, mfc=P.FIXED, mec="white", mew=0.6, zorder=9)
        ys.append(f)
        style(ax, fs)
        ax.set_xticks(XS, ["6", "", "12", "18", "24", "30"])
        lo, hi = min(ys), max(ys)
        ax.set_ylim(lo - 0.08 * (hi - lo), hi + 0.08 * (hi - lo))
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        n = n_guide(ax, D, key, sign, ax.get_ylim()[0], label=False)
        last = 24 if key.startswith("nrmse") else 30
        ntxt = f"N ≈ {n:.0f}" if isinstance(n, float) else ("N ≤ 6" if isinstance(n, str) else f"N > {last}")
        ax.set_title(f"({chr(97 + k)}) {title} {'↑' if sign > 0 else '↓'}", loc="left", fontsize=fs, color=GREY, pad=11)
        ax.text(0.0, 1.03, ntxt, transform=ax.transAxes, fontsize=fs - 0.4, color=P.CSD_TXT, ha="left", va="bottom")
        if k >= len(mets) - 4:
            ax.set_xlabel("directions per shell", fontsize=fs, color=GREY, labelpad=1)
    axs.flat[15].axis("off")
    lg = axs.flat[14]
    lg.axis("off")
    hs = [Line2D([], [], color=P.OURS, lw=LW, marker="o", ms=MS - 1, mfc=P.OURS, mec="white"),
          Line2D([], [], color=P.INR, lw=LW, marker="^", ms=MS - 1, mfc=P.INR_FILL, mec=P.darker(P.INR_FILL)),
          Line2D([], [], color=P.CSD, lw=LW, marker="o", ms=MS - 1, mfc=P.CSD, mec=P.darker(P.CSD)),
          Line2D([], [], color=P.lighter(P.CSD), lw=1.0, ls="--", marker="o", ms=3.4, mfc="white",
                 mec=P.darker(P.lighter(P.CSD), 0.85)),
          Line2D([], [], ls="none", marker="D", ms=MS - 2.2, mfc=P.FIXED, mec="white")]
    lg.legend(hs, ["LobeINR", "INR-MSMT-CSD", "MSMT-CSD, lmax 8", "MSMT-CSD, lmax 4", "LobeINR (fixed) at 6"],
              loc="upper left", fontsize=fs, frameon=False, handlelength=2.4, labelcolor=GREY, borderaxespad=0,
              bbox_to_anchor=(-0.08, 1.2))
    lg.text(-0.08, -0.02, "N: directions per shell at which\nMSMT-CSD lmax 8 (linear interp.)\nmatches LobeINR at 6.\n"
            "NRMSE: own withheld set per\nsetting; none at 30.", transform=lg.transAxes, fontsize=fs - 0.6,
            color=GREY, ha="left", va="bottom", linespacing=1.15)
    P.save(fig, out, "C2_protocol_appendix")


if __name__ == "__main__":
    D = json.loads(Path(sys.argv[1]).read_text())
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    fig_a(D, out)
    fig_b(D, out)
    fig_c(D, out)
