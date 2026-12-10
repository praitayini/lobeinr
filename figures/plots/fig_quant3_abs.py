"""Fig 3 (quantitative), absolute-value draft: (a)-(h) show each method's per-subject value (not differences vs LobeINR),
box over subjects + subject dots joined across methods by thin gray lines + white mean dot, one method order in every panel
with LobeINR (Ours) last and highlighted. Values: numbers_n10/out/per_subject.json (sp6_a2block, the values behind Table 2 /
\\nLsn... macros; angle = Table 2 AngErr, each method's own matched fixels). Stars: \\nsig in numbers.tex for that cell
(g: E1 vs INR and E3 vs Fixed primary Holm p, else secondary BH; h: E2 vs INR primary, else secondary; no test -> no star).
NODF is drawn as an off-scale arrow (mean printed) when including it would widen the axis more than NODF_SQUASH.
(i)-(j) and the legend: fig_quant3_a2.py's code, unchanged.
"""
import json
import re
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fig_quant3_a2 as Q  # noqa: E402
from fig_quant3_a2 import FS, GREY, LINE, QCOL, QMK, REF, SHORT, edge, plt, style  # noqa: E402

MP = Q.MP
NUMDIR = Path(os.environ["NUMBERS_OUT"])
ORDER = ["msmt_csd", "nesh", "nodf", "shorepred", "inr_msmtcsd", "a2ll", "r2b", "a2"]
TOK = {"a2": "Ours", "a2ll": "OursLL", "r2b": "Fixed", "inr_msmtcsd": "INR", "msmt_csd": "MSMT", "nesh": "NeSH",
       "nodf": "NODF", "shorepred": "SP"}
PANELS = [("nrmse3000", "NRMSEbThree", "(a) NRMSE, b=3000 ↓", "{:.2f}"),
          ("dfa", "FAerr", "(b) |ΔFA| ↓", "{:.2f}"),
          ("dmd", "MDerr", r"(c) |ΔMD|, $\mathregular{10^{-3}}$ mm²/s ↓", "{:.2f}"),
          ("acc", "ACCzero", "(d) ACC, l≥0 ↑", "{:.2f}"),
          ("ang", "AngErr", "(e) Fixel angle error (°) ↓", "{:.1f}"),
          ("dice", "DiceAll", "(f) Bundle Dice ↑", "{:.2f}"),
          ("areag", "AreaFullAll", "(g) Area, all weak, full ref. ↑", "{:.3f}"),
          ("areah", "AreaConsMid", "(h) Area, 45–60°, reliable ↑", "{:.3f}")]
PRIMARY = {("AreaFullAll", "INR"): "nEOneP", ("AreaFullAll", "Fixed"): "nEThreeP", ("AreaConsMid", "INR"): "nETwoP"}
NODF_SQUASH = 1.5
HILITE = "#e9eff6"


def macros():
    txt = (NUMDIR / "numbers.tex").read_text()
    return {m.group(1): m.group(2) for m in re.finditer(r"\\newcommand\{\\(\w+)\}\{(.*)\}\s*$", txt, re.M)}


def star(mac, tk, m):
    """(starred, source) for method m vs Ours on Table 2 metric tk."""
    if m == REF:
        return False, None
    t = TOK[m]
    if (tk, t) in PRIMARY:
        p = float(mac[PRIMARY[(tk, t)]])
        return p < 0.05, f"{PRIMARY[(tk, t)]}={p}"
    v = mac.get(f"nLsn{t}{tk}")
    if v is None:
        return False, "no macro"
    q = mac.get(f"nLsn{t}{tk}Q")
    if q is None:
        return False, "no test in Table 2"
    return "\\nsig" in v, f"q={q}"


def table_check(mac, tk, m, v):
    """Per-subject mean/SD vs the printed Table 2 cell (to its printed precision)."""
    s = mac.get(f"nLsn{TOK[m]}{tk}")
    mm = re.match(r"\s*([-\d.]+)\s*\$\\pm\$\s*([-\d.]+)", s or "")
    if not mm:
        return None
    mt, st = mm.group(1), mm.group(2)
    dec = len(mt.split(".")[1]) if "." in mt else 0
    got_m, got_s = round(float(np.mean(v)), dec), round(float(np.std(v, ddof=1)), dec)
    ok = abs(got_m - float(mt)) < 0.6 * 10 ** -dec and abs(got_s - float(st)) < 0.6 * 10 ** -dec
    return {"table": s.replace("$\\pm$", "±"), "fig_mean": float(np.mean(v)), "fig_sd": float(np.std(v, ddof=1)), "ok": ok}


def boxes(ax, vals, subs, title, fmt, stars, jit, narrow=False):
    xs = np.arange(len(ORDER))
    v_all = {m: np.array([vals[m][s] for s in subs if s in vals[m]]) for m in ORDER}
    rest = np.concatenate([v for m, v in v_all.items() if m != "nodf"])
    lo, hi = rest.min(), rest.max()
    nv = v_all["nodf"]
    lo2, hi2 = min(lo, nv.min()), max(hi, nv.max())
    nodf_off = (hi2 - lo2) > NODF_SQUASH * (hi - lo)
    if not nodf_off:
        lo, hi = lo2, hi2
    rng = hi - lo
    lo, hi = lo - 0.08 * rng, hi + 0.20 * rng
    ax.set_ylim(lo, hi)
    span = hi - lo
    ax.axvspan(len(ORDER) - 1.5, len(ORDER) - 0.5, color=HILITE, zorder=0, lw=0)
    for s in subs:
        ys = [vals[m].get(s, np.nan) if not (m == "nodf" and nodf_off) else np.nan for m in ORDER]
        ax.plot(xs + jit[s], ys, color="#cfcfcf", lw=0.45, zorder=1)
    info = {}
    for k, m in enumerate(ORDER):
        v, c = v_all[m], QCOL[m]
        info[m] = {"n": len(v), "mean": float(v.mean()), "median": float(np.median(v))}
        ours = m == REF
        if m == "nodf" and nodf_off:
            up = nv.mean() > hi
            y = hi if up else lo
            y0 = y - (1 if up else -1) * 0.20 * span
            ax.annotate("", xy=(k, y), xytext=(k, y0), arrowprops=dict(arrowstyle="-|>", color=edge(c), lw=0.9, mutation_scale=7),
                        annotation_clip=False, zorder=6)
            ax.text(k, y0 - (1 if up else -1) * 0.02 * span, fmt.format(nv.mean()) + ("*" if stars[m] else ""), ha="center",
                    va="top" if up else "bottom", fontsize=FS - 1.6, color=edge(c, 0.55), zorder=6)
            info[m]["off_scale"] = True
            continue
        q25, q50, q75 = np.percentile(v, [25, 50, 75])
        iqr = q75 - q25
        wlo, whi = v[v >= q25 - 1.5 * iqr].min(), v[v <= q75 + 1.5 * iqr].max()
        ec, lw = (edge(c, 0.45), 1.3) if ours else (edge(c), 0.7)
        ax.add_patch(plt.Rectangle((k - 0.34, q25), 0.68, q75 - q25, fc=c, ec=ec, lw=lw, alpha=0.85, zorder=3))
        ax.plot([k - 0.34, k + 0.34], [q50] * 2, color=edge(c, 0.45), lw=1.1, zorder=4)
        ax.plot([k, k], [wlo, q25], color=ec, lw=lw, zorder=2); ax.plot([k, k], [q75, whi], color=ec, lw=lw, zorder=2)
        sj = [s for s in subs if s in vals[m]]
        ax.plot(k + np.array([jit[s] for s in sj]), [vals[m][s] for s in sj], "o", ls="none", ms=1.9, mfc=edge(c, 0.55), mec="none",
                alpha=0.9, zorder=5)
        ax.plot([k], [v.mean()], "o", ms=3.0, mfc="white", mec="#222", mew=0.5, zorder=6)
        if stars[m]:
            ax.text(k, max(v.max(), whi) + 0.015 * span, "*", ha="center", va="bottom", fontsize=FS + 0.6, color="#222", zorder=7)
    ax.set_xlim(-0.6, len(ORDER) - 0.4)
    if narrow:
        ax.set_xticks(xs, [SHORT[m] for m in ORDER], fontsize=FS, rotation=60, ha="right", rotation_mode="anchor")
    else:
        ax.set_xticks(xs, [SHORT[m] for m in ORDER], fontsize=FS, rotation=35, ha="right")
    ax.get_xticklabels()[-1].set_fontweight("bold")
    ax.tick_params(axis="x", length=1.5, pad=1)
    ax.set_title(title, loc="left", fontsize=FS, color=GREY, pad=3)
    style(ax)
    return info


def main():
    subs = Q.subjects("heldout")
    blk = json.loads((NUMDIR / "per_subject.json").read_text())["sp6_a2block"]
    mac = macros()
    old = json.loads((MP / "plots/out/fig_quant3.json").read_text())
    order_s = np.random.default_rng(0).permutation(len(subs))
    jit = {s: float(x) for s, x in zip(subs, np.linspace(-0.2, 0.2, len(subs))[order_s])}

    fig = plt.figure(figsize=(6.0, 5.6))
    g0 = fig.add_gridspec(3, 1, hspace=0.62, left=0.08, right=0.995, top=0.962, bottom=0.165)
    rA = g0[0].subgridspec(1, 3, wspace=0.32)
    rB = g0[1].subgridspec(1, 3, wspace=0.32)
    r2 = g0[2].subgridspec(1, 4, width_ratios=[1.3, 1.3, 1, 1], wspace=0.42)
    info = {"reference_method": REF, "level": "subject", "absolute": True, "order": ORDER, "stars": {}, "table_check": {}}
    for k, (key, tk, title, fmt) in enumerate(PANELS):
        vals = {m: blk[f"{TOK[m]}|{tk}"] for m in ORDER}
        st = {m: star(mac, tk, m) for m in ORDER}
        info["stars"][key] = {m: s for m, s in st.items() if m != REF}
        info["table_check"][key] = {m: table_check(mac, tk, m, list(vals[m].values())) for m in ORDER}
        if k < 6:
            ax = fig.add_subplot((rA if k < 3 else rB)[0, k % 3])
        else:
            ax = fig.add_subplot(r2[0, k - 6])
            ok = "g_area_full_weak_all" if key == "areag" else "h_area_cons_45_60"
            info["table_check"][key + "_vs_fig_quant3_area"] = max(
                abs(old[ok][m]["per_subject"][s] - vals[m][s]) for m in ORDER for s in vals[m])
        info[key] = boxes(ax, vals, subs, title, fmt, {m: s[0] for m, s in st.items()}, jit, narrow=k >= 6)

    # (i)-(j): fig_quant3_a2.main's curves, verbatim
    BAND, MS, AN, C = Q.BAND, Q.MS, Q.AN, Q.curves_all(subs)
    for j, (ref, cls, title, yl) in enumerate((("full", "weak all", "(i) Weak", "weak 2nd-fiber recall"),
                                               ("cons", "weak 45-60", "(j) 45–60°, reliable", None))):
        ax = fig.add_subplot(r2[0, 2 + j])
        ax.axvspan(*BAND, color="#e8ecef", zorder=0, lw=0)
        for m in MS:
            cs = [C[m][s][ref] for s in subs if C[m][s] is not None and ref in C[m][s] and C[m][s][ref].get(cls) is not None]
            if not cs:
                continue
            x = np.mean([c["x"] for c in cs], 0); y = np.mean([c[cls] for c in cs], 0)
            ax.plot(x, y, "-", color=LINE[m], lw=1.6 if m == REF else 1.0, zorder=5 if m == REF else 3)
            if m in QMK:
                ax.plot(x, y, QMK[m], ls="none", ms=2.2, mfc=LINE[m], mec=edge(QCOL[m]), mew=0.4, zorder=4)
            kk = AN.THR.index(0.1)
            ax.plot(x[kk], y[kk], QMK.get(m, "o"), color=QCOL[m], mec=edge(QCOL[m]), ms=3.4 if m in QMK else 3, mew=0.6, zorder=6)
        ax.set_xlim(0, 1.0); ax.set_xticks([0, 0.5, 1.0])
        ax.set_title(title, loc="left", fontsize=FS, color=GREY, pad=3)
        ax.set_xlabel("false fixels / WM voxel", fontsize=FS, color=GREY, labelpad=1)
        if yl:
            ax.set_ylabel(yl, fontsize=FS, color=GREY, labelpad=1)
        style(ax)
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    nsub = {m: sum(C[m][s] is not None for s in subs) for m in MS}

    def lab(m):
        return Q.LAB[m] + (f", n={nsub[m]}" if nsub[m] < len(subs) else "")
    hs = [(Patch(fc=QCOL[m], ec=edge(QCOL[m]), lw=0.7), Line2D([], [], marker=QMK[m], ls="none", ms=3.4, mfc=LINE[m], mec=edge(QCOL[m]), mew=0.6))
          if m in QMK else Patch(fc=QCOL[m], ec=edge(QCOL[m]), lw=0.7) for m in MS]
    fig.legend(handles=hs, labels=[lab(m) for m in MS], handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)}, loc="lower center",
               ncol=3, fontsize=FS, frameon=False, handletextpad=0.4, columnspacing=0.9, bbox_to_anchor=(0.5, 0.0))
    OUT = Path(os.environ["FIG_OUT"])
    fig.savefig(OUT / "fig_quant3_abs.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig_quant3_abs_150dpi.png", bbox_inches="tight", dpi=150)
    plt.close(fig)
    (OUT / "fig_quant3_abs.json").write_text(json.dumps(info, indent=1, default=str))
    for key, *_ in PANELS:
        print(key, "off:", [m for m in ORDER if info[key][m].get("off_scale")],
              "stars:", {SHORT[m]: s[1] for m, s in info["stars"][key].items() if s[0]},
              "nostar:", {SHORT[m]: s[1] for m, s in info["stars"][key].items() if not s[0]})
        bad = {m: c for m, c in info["table_check"][key].items() if c and not c["ok"]}
        if bad:
            print("  TABLE MISMATCH", bad)
    print("area vs fig_quant3.json max|diff|:", info["table_check"]["areag_vs_fig_quant3_area"], info["table_check"]["areah_vs_fig_quant3_area"])


if __name__ == "__main__":
    main()
