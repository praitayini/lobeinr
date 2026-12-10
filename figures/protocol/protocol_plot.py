"""Protocol-plot mock-ups (A main, B main alternative, C appendix) from protocol_hcp_sub102816.json.

Paper style of fig_quant3_a2.py / fig12/style.py: LobeINR (Ours) = A2 (learned noise) in the LobeINR blue, MSMT-CSD in the
baseline soft red, INR-MSMT-CSD light blue triangle, LobeINR fixed noise teal diamond. Arial stands in for Nimbus Sans
(same metrics). N = first direction count where the MSMT-CSD curve, linearly interpolated, reaches Ours at 6.
Usage: python3 protocol_plot.py <json> <outdir>
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mc  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crossing import XS, crossing  # noqa: E402

FS = 7.4
GREY, HAIR, GRID = "#6b7780", "#8a959e", "#e3e7ea"
CSD, CSD_TXT = "#e39a8f", "#b95546"
OURS = "#23518f"
INR, INR_FILL, INR_TXT = "#8bb9e3", "#a9cbe8", "#3c79b0"
FIXED = "#2f8a8a"
LW, MS = 1.5, 6.0          # 2 px line, 8 px marker at 96 px/in

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": FS,
                     "pdf.fonttype": 42, "axes.edgecolor": HAIR, "axes.labelcolor": GREY, "xtick.color": GREY,
                     "ytick.color": GREY, "axes.spines.top": False, "axes.spines.right": False, "mathtext.fontset": "cm"})


def darker(c, f=0.72):
    r, g, b = mc.to_rgb(c)
    return (r * f, g * f, b * f)


def lighter(c, f=0.45):
    r, g, b = mc.to_rgb(c)
    return (r + (1 - r) * f, g + (1 - g) * f, b + (1 - b) * f)


# key, sign (+1 higher is better), panel title
METRICS = [("area full weak all", 1, "Area, weak"), ("area full weak 45-60", 1, "Area, 45–60°"),
           ("area full weak >=60", 1, "Area, ≥60°"), ("area cons weak all", 1, "Area, weak, reliable"),
           ("area cons weak 45-60", 1, "Area, 45–60°, reliable"), ("area cons weak >=60", 1, "Area, ≥60°, reliable"),
           ("wm_false", -1, "False fixels / WM voxel"), ("default_weak full", 1, "Weak recall at 0.1"),
           ("default_weak cons", 1, "Weak recall at 0.1, rel."), ("lobe2_rec_weak", 1, "Weak recall, summary"),
           ("f1", 1, "Fixel F1"), ("acc", 1, "ACC (l ≥ 2)"), ("acc_l0", 1, "ACC (l ≥ 0)"),
           ("nrmse_b1000", -1, "NRMSE, b = 1000"), ("nrmse_b3000", -1, "NRMSE, b = 3000")]
X_INR, X_FIXED = 4.9, 7.2      # markers at 6 dodged so they do not hide each other


def style_ax(ax, fs=FS):
    ax.set_xlim(4.0, 31.4)
    ax.set_xticks(XS, [str(x) for x in XS])
    ax.tick_params(labelsize=fs, length=2, width=0.5, pad=1.5)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_linewidth(0.5)
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def csd_curve(ax, D, key, l=8, light=False):
    xs = [x for x in XS if D[f"MSMT-CSD l{l} @{x}"].get(key) is not None]
    ys = [D[f"MSMT-CSD l{l} @{x}"][key] for x in xs]
    if light:
        c = lighter(CSD)
        ax.plot(xs, ys, "--", color=c, lw=1.0, zorder=2, dashes=(3, 2))
        ax.plot(xs, ys, "o", ms=3.6, mfc="white", mec=darker(c, 0.85), mew=0.7, zorder=3)
    else:
        ax.plot(xs, ys, "-", color=CSD, lw=LW, zorder=3)
        ax.plot(xs, ys, "o", ms=MS, mfc=CSD, mec=darker(CSD), mew=0.6, zorder=4)


def ours_line(ax, v):
    ax.axhline(v, color=OURS, lw=LW, ls=(0, (4, 2.5)), zorder=5)
    ax.plot([6], [v], "o", ms=MS + 0.4, mfc=OURS, mec="white", mew=0.9, zorder=7)


def inr_at6(ax, D, key, x=X_INR):
    ax.plot([x], [D["INR-MSMT-CSD @6"][key]], "^", ms=MS - 0.6, mfc=INR_FILL, mec=darker(INR_FILL), mew=0.6, zorder=6)


def fixed_at6(ax, D, key):
    ax.plot([X_FIXED], [D["LobeINR fixed @6"][key]], "D", ms=MS - 2.0, mfc=FIXED, mec="white", mew=0.6, zorder=8)


def drop(ax, n, v):
    ax.plot([n, n], [ax.get_ylim()[0], v], color=GREY, lw=0.6, zorder=2)
    ax.plot([n], [v], "o", ms=3.2, mfc="white", mec=GREY, mew=0.7, zorder=8)


def n_of(D, key, sign, l=8, who="A2 @6"):
    return crossing(XS, [D[f"MSMT-CSD l{l} @{x}"].get(key) for x in XS], D[who][key], sign)


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=300)
    plt.close(fig)


def weak_panel(ax, D, labels=True):
    key = "area full weak all"
    v = D["A2 @6"][key]
    csd_curve(ax, D, key)
    ours_line(ax, v)
    inr_at6(ax, D, key, x=6)
    style_ax(ax)
    ax.set_ylim(0.10, 0.45)
    ax.set_yticks([0.1, 0.2, 0.3, 0.4])
    n = n_of(D, key, 1)
    drop(ax, n, v)
    ax.text(n + 0.6, 0.112, f"≈ {n:.0f} directions", color=GREY, fontsize=FS, ha="left", va="bottom")
    if labels:
        ax.text(25.0, 0.372, "MSMT-CSD", color=CSD_TXT, fontsize=FS, ha="left", va="top")
        ax.text(30.6, v + 0.009, "LobeINR at 6", color=OURS, fontsize=FS, ha="right", va="bottom", weight="bold")
        ax.text(6, D["INR-MSMT-CSD @6"][key] + 0.014, "INR", color=INR_TXT, fontsize=FS, ha="center", va="bottom")


def fig_a(D, out):
    fig, ax = plt.subplots(figsize=(3.1, 2.05))
    fig.subplots_adjust(left=0.15, right=0.97, top=0.97, bottom=0.19)
    weak_panel(ax, D)
    ax.set_xlabel("directions per shell", fontsize=FS, color=GREY, labelpad=1.5)
    ax.set_ylabel("area, weak crossings ↑", fontsize=FS, color=GREY, labelpad=2)
    save(fig, out, "A_protocol_main")


def fig_b(D, out):
    fig, axs = plt.subplots(1, 3, figsize=(6.3, 1.85))
    fig.subplots_adjust(left=0.065, right=0.99, top=0.88, bottom=0.2, wspace=0.28)
    weak_panel(axs[0], D)
    axs[0].set_title("(a) Area, weak ↑", loc="left", fontsize=FS, color=GREY, pad=3)

    ax, key = axs[1], "wm_false"
    v = D["A2 @6"][key]
    csd_curve(ax, D, key)
    ours_line(ax, v)
    inr_at6(ax, D, key)
    style_ax(ax)
    ax.set_ylim(0.40, 1.0)
    ax.set_yticks([0.4, 0.6, 0.8, 1.0])
    ax.text(30.6, v + 0.012, "not reached by 30", color=GREY, fontsize=FS, ha="right", va="bottom")
    ax.set_title("(b) False fixels / WM voxel ↓", loc="left", fontsize=FS, color=GREY, pad=3)

    ax, key = axs[2], "area cons weak 45-60"
    v = D["A2 @6"][key]
    csd_curve(ax, D, key)
    ours_line(ax, v)
    inr_at6(ax, D, key)
    style_ax(ax)
    ax.set_ylim(0.10, 0.38)
    ax.set_yticks([0.1, 0.2, 0.3])
    n = n_of(D, key, 1)
    drop(ax, n, v)
    ax.text(n + 0.6, 0.11, f"≈ {n:.0f} directions", color=GREY, fontsize=FS, ha="left", va="bottom")
    ax.set_title("(c) Area, 45–60°, reliable ↑", loc="left", fontsize=FS, color=GREY, pad=3)
    for ax in axs:
        ax.set_xlabel("directions per shell", fontsize=FS, color=GREY, labelpad=1.5)
    save(fig, out, "B_protocol_three_panels")


def fmt(n, last):
    if n is None:
        return f"not reached by {last}"
    if isinstance(n, str):
        return "≤ 6 (better at 6)"
    return f"N ≈ {n:.0f}"


def fig_c(D, out):
    fs = FS - 0.4
    fig, axs = plt.subplots(4, 4, figsize=(6.3, 6.9))
    fig.subplots_adjust(left=0.06, right=0.99, top=0.93, bottom=0.06, wspace=0.36, hspace=0.72)
    for k, (ax, (key, sign, title)) in enumerate(zip(axs.flat, METRICS)):
        v = D["A2 @6"][key]
        csd_curve(ax, D, key, l=4, light=True)
        csd_curve(ax, D, key)
        ours_line(ax, v)
        inr_at6(ax, D, key)
        fixed_at6(ax, D, key)
        style_ax(ax, fs)
        ax.set_xticks(XS, ["6", "", "12", "18", "24", "30"])
        ys = [D[f"MSMT-CSD l{l} @{x}"].get(key) for l in (4, 8) for x in XS]
        ys = [y for y in ys if y is not None] + [v, D["INR-MSMT-CSD @6"][key], D["LobeINR fixed @6"][key]]
        lo, hi = min(ys), max(ys)
        ax.set_ylim(lo - 0.08 * (hi - lo), hi + 0.08 * (hi - lo))
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        last = 24 if key.startswith("nrmse") else 30
        n8, n4 = n_of(D, key, sign, 8), n_of(D, key, sign, 4)
        ax.set_title(f"({chr(97 + k)}) {title} {'↑' if sign > 0 else '↓'}", loc="left", fontsize=fs, color=GREY, pad=19)
        ax.text(0.0, 1.115, f"lmax 8: {fmt(n8, last)}", transform=ax.transAxes, fontsize=fs - 0.4, color=CSD_TXT,
                ha="left", va="bottom")
        ax.text(0.0, 1.02, f"lmax 4: {fmt(n4, last)}", transform=ax.transAxes, fontsize=fs - 0.4,
                color=darker(lighter(CSD), 0.75), ha="left", va="bottom")
        if isinstance(n8, float):
            drop(ax, n8, v)
        if k >= 11:
            ax.set_xlabel("directions per shell", fontsize=fs, color=GREY, labelpad=1)
    lg = axs.flat[15]
    lg.axis("off")
    hs = [Line2D([], [], color=CSD, lw=LW, marker="o", ms=MS - 1, mfc=CSD, mec=darker(CSD), mew=0.6),
          Line2D([], [], color=lighter(CSD), lw=1.0, ls="--", marker="o", ms=3.6, mfc="white",
                 mec=darker(lighter(CSD), 0.85)),
          Line2D([], [], color=OURS, lw=LW, ls=(0, (4, 2.5)), marker="o", ms=MS - 0.6, mfc=OURS, mec="white"),
          Line2D([], [], ls="none", marker="^", ms=MS - 0.6, mfc=INR_FILL, mec=darker(INR_FILL), mew=0.6),
          Line2D([], [], ls="none", marker="D", ms=MS - 2.0, mfc=FIXED, mec="white", mew=0.6)]
    labs = ["MSMT-CSD, lmax 8", "MSMT-CSD, lmax 4", "LobeINR at 6", "INR-MSMT-CSD at 6", "fixed noise at 6"]
    lg.legend(hs, labs, loc="upper left", fontsize=fs, frameon=False, handlelength=2.4, handletextpad=0.5,
              labelcolor=GREY, borderaxespad=0, bbox_to_anchor=(-0.08, 1.25))
    lg.text(-0.08, -0.02, "N: directions per shell at which\nMSMT-CSD (linear interp.)\nmatches LobeINR at 6.\nNRMSE: own withheld set\nper setting; none at 30.", transform=lg.transAxes, fontsize=fs - 0.6,
            color=GREY, ha="left", va="bottom", linespacing=1.15)
    save(fig, out, "C_protocol_appendix")


if __name__ == "__main__":
    D = json.loads(Path(sys.argv[1]).read_text())
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    fig_a(D, out)
    fig_b(D, out)
    fig_c(D, out)
