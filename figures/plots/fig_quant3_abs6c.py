"""Fig 3 (quantitative), absolute-value draft as fig_quant3_abs6b.py but plain box plots: no subject lines or dots; box =
IQR, median line, whiskers to the extreme subjects within 1.5 IQR, subjects beyond as small open circles, white mean marker.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fig_quant3_a2 as Q  # noqa: E402
from fig_quant3_a2 import FS, GREY, LINE, QCOL, REF, SHORT, edge, plt, style  # noqa: E402
from fig_quant3_abs import HILITE, NUMDIR, PANELS, TOK, macros, star, table_check  # noqa: E402

MP = Q.MP
ORDER = ["msmt_csd", "nesh", "shorepred", "inr_msmtcsd", "a2"]   # NODF not shown (appendix text only)
TICK = dict(SHORT, shorepred="SP")
LAB = dict(Q.LAB, shorepred="SHOREPred (SP)")
CURVE_MS = [m for m in Q.MS if m not in ("a2ll", "r2b", "nodf")]
HW = 0.40
QMK = {m: k for m, k in Q.QMK.items() if m != "inr_msmtcsd"}   # INR drawn like the others: plain curve, round dot
TITLE = "black"
TITLE_FS = 8.5
# titles must fit the panel width: the full wording is used where it fits, else the short one (checked after drawing)
FULL_TITLE = {"acc": "(d) ACC, ℓ≥0 ↑", "areag": "(g) Area, all weak ↑", "areah": "(h) Area, 45–60°, reliable ↑"}
FALLBACK = {"(g) Area, all weak ↑": "(g) Weak ↑", "(h) Area, 45–60°, reliable ↑": "(h) 45–60°, rel. ↑",
            "(j) 45–60°, reliable": "(j) 45–60°, rel."}
from matplotlib import font_manager as _fm  # noqa: E402
for _f in ("texgyreheros-regular.otf", "texgyreheros-bold.otf"):   # loaded from plots/fonts only, not installed
    _fm.fontManager.addfont(str(HERE / "fonts" / _f))
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["TeX Gyre Heros", "Nimbus Sans", "DejaVu Sans"],
                     "pdf.fonttype": 42, "ps.fonttype": 42, "text.hinting": "no_hinting"})


def boxes(ax, vals, title, fmt, stars):
    xs = np.arange(len(ORDER))
    v_all = {m: np.array(list(vals[m].values())) for m in ORDER}
    rest = np.concatenate(list(v_all.values()))
    lo, hi = rest.min(), rest.max()
    rng = hi - lo
    lo, hi = lo - 0.08 * rng, hi + 0.20 * rng
    ax.set_ylim(lo, hi)
    span = hi - lo
    ax.axvspan(len(ORDER) - 1.5, len(ORDER) - 0.5, color=HILITE, zorder=0, lw=0)
    info = {}
    for k, m in enumerate(ORDER):
        v, c = v_all[m], QCOL[m]
        info[m] = {"n": len(v), "mean": float(v.mean()), "median": float(np.median(v))}
        q25, q50, q75 = np.percentile(v, [25, 50, 75])
        iqr = q75 - q25
        inl = (v >= q25 - 1.5 * iqr) & (v <= q75 + 1.5 * iqr)
        wlo, whi = v[inl].min(), v[inl].max()
        out = v[~inl]
        info[m]["outliers"] = out.tolist()
        ec, lw = (edge(c, 0.45), 1.3) if m == REF else (edge(c), 0.7)
        ax.add_patch(plt.Rectangle((k - HW, q25), 2 * HW, q75 - q25, fc=c, ec=ec, lw=lw, alpha=0.85, zorder=3))
        ax.plot([k - HW, k + HW], [q50] * 2, color=edge(c, 0.45), lw=1.1, zorder=4)
        ax.plot([k, k], [wlo, q25], color=ec, lw=lw, zorder=2); ax.plot([k, k], [q75, whi], color=ec, lw=lw, zorder=2)
        for y in (wlo, whi):
            ax.plot([k - 0.15, k + 0.15], [y, y], color=ec, lw=lw, zorder=2)
        if len(out):
            ax.plot([k] * len(out), out, "o", ls="none", ms=2.4, mfc="none", mec=edge(c, 0.55), mew=0.6, zorder=5)
        ax.plot([k], [v.mean()], "o", ms=3.0, mfc="white", mec="#222", mew=0.5, zorder=6)
        if stars[m]:
            ax.text(k, max(v.max(), whi) + 0.015 * span, "*", ha="center", va="bottom", fontsize=FS + 0.6, color="#222", zorder=7)
    ax.set_xlim(-0.6, len(ORDER) - 0.4)
    ax.set_xticks(xs, [TICK[m] for m in ORDER], fontsize=FS, rotation=90, ha="right", va="center", rotation_mode="anchor")
    ax.get_xticklabels()[-1].set_fontweight("bold")
    ax.tick_params(axis="x", length=1.5, pad=1)
    ax.set_title(title, loc="left", fontsize=TITLE_FS, fontweight="normal", color=TITLE, pad=3)
    style(ax)
    return info


def main():
    subs = Q.subjects("heldout")
    blk = json.loads((NUMDIR / "per_subject.json").read_text())["sp6_a2block"]
    mac = macros()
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
        ax = fig.add_subplot((rA if k < 3 else rB)[0, k % 3]) if k < 6 else fig.add_subplot(r2[0, k - 6])
        info[key] = boxes(ax, vals, FULL_TITLE.get(key, title), fmt, {m: s[0] for m, s in st.items()})
        if key == "areag":
            ax.set_ylabel("frontier area", fontsize=FS, color=GREY, labelpad=1)

    BAND, AN, C = Q.BAND, Q.AN, Q.curves_all(subs)
    for j, (ref, cls, title, yl) in enumerate((("full", "weak all", "(i) Weak", "weak 2nd-fiber recall"),
                                               ("cons", "weak 45-60", "(j) 45–60°, reliable", None))):
        ax = fig.add_subplot(r2[0, 2 + j])
        ax.axvspan(*BAND, color="#e8ecef", zorder=0, lw=0)
        for m in CURVE_MS:
            cs = [C[m][s][ref] for s in subs if C[m][s] is not None and ref in C[m][s] and C[m][s][ref].get(cls) is not None]
            if not cs:
                continue
            x = np.mean([c["x"] for c in cs], 0); y = np.mean([c[cls] for c in cs], 0)
            ax.plot(x, y, "-", color=LINE[m], lw=1.6 if m == REF else 1.0, zorder=5 if m == REF else 3)
            if m in QMK:
                ax.plot(x, y, QMK[m], ls="none", ms=2.2, mfc=LINE[m], mec=edge(QCOL[m]), mew=0.4, zorder=4)
            kk = AN.THR.index(0.1)
            if x[kk] <= 1.0:
                ax.plot(x[kk], y[kk], QMK.get(m, "o"), color=QCOL[m], mec=edge(QCOL[m]), ms=3.4 if m in QMK else 3, mew=0.6, zorder=6)
            else:   # default-threshold point beyond the x range: half marker at the edge + value
                ax.plot(1.0, y[kk], ">", color=QCOL[m], mec=edge(QCOL[m]), ms=3.4, mew=0.6, zorder=6, clip_on=False)
                if ref == "full":   # free space left of the marker
                    ax.text(0.97, y[kk], f"{TICK[m]} {x[kk]:.2f} →", ha="right", va="center", fontsize=FS - 1, color=edge(QCOL[m], 0.6), zorder=7)
                else:               # curves crowd the right edge: label in the free strip above them, thin leader to the marker
                    ax.annotate(f"{TICK[m]} {x[kk]:.2f}", xy=(1.0, y[kk]), xycoords="data", xytext=(0.9, 0.97), textcoords="axes fraction",
                                ha="right", va="top", fontsize=FS - 1, color=edge(QCOL[m], 0.6), zorder=7,
                                arrowprops=dict(arrowstyle="-", color=edge(QCOL[m], 0.6), lw=0.5, shrinkA=1, shrinkB=2))
                info.setdefault("curve_offscale", {})[f"{m}_{ref}"] = [float(x[kk]), float(y[kk])]
        ax.set_xlim(0, 1.0); ax.set_xticks([0, 0.5, 1.0])
        ax.set_title(title, loc="left", fontsize=TITLE_FS, fontweight="normal", color=TITLE, pad=3)
        ax.set_xlabel("false fixels / WM voxel", fontsize=FS, color=GREY, labelpad=1)
        if yl:
            ax.set_ylabel(yl, fontsize=FS, color=GREY, labelpad=1)
        style(ax)
        ax.yaxis.set_major_locator(plt.MultipleLocator(0.1))   # same step in (i) and (j)
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    nsub = {m: sum(C[m][s] is not None for s in subs) for m in Q.MS}

    def lab(m):
        return LAB[m] + (f", n={nsub[m]}" if nsub[m] < len(subs) else "")
    hs = [(Patch(fc=QCOL[m], ec=edge(QCOL[m]), lw=0.7), Line2D([], [], marker=QMK[m], ls="none", ms=3.4, mfc=LINE[m], mec=edge(QCOL[m]), mew=0.6))
          if m in QMK else Patch(fc=QCOL[m], ec=edge(QCOL[m]), lw=0.7) for m in CURVE_MS]
    LEG = ORDER   # box order, read row by row: matplotlib fills columns, so interleave for 3 columns x 2 rows
    hs = [Patch(fc=QCOL[m], ec=edge(QCOL[m]), lw=0.7) for m in LEG]
    rowwise = [0, 3, 1, 4, 2]   # 5 entries, 3 columns: MSMT NeSH SP / INR Ours
    fig.legend(handles=[hs[i] for i in rowwise], labels=[lab(LEG[i]) for i in rowwise], handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)}, loc="lower center",
               ncol=3, fontsize=FS, frameon=False, handletextpad=0.4, columnspacing=0.9, bbox_to_anchor=(0.5, 0.0))
    fig.canvas.draw()
    rr = fig.canvas.get_renderer()
    for ax in fig.axes:
        t = ax._left_title
        if t.get_window_extent(rr).x1 > ax.get_window_extent(rr).x1 and t.get_text() in FALLBACK:
            print("title", t.get_text(), "too wide -> short")
            t.set_text(FALLBACK[t.get_text()])
    fig.canvas.draw()
    for ax in fig.axes:
        t = ax._left_title
        over = t.get_window_extent(rr).x1 - ax.get_window_extent(rr).x1
        print("title", t.get_text(), "overhang px:", round(over, 1), "FITS" if over <= 0 else "TOO WIDE")
        info.setdefault("titles", []).append(t.get_text())
    OUT = Path(os.environ.get("OUTDIR", os.environ["FIG_OUT"]))
    fig.savefig(OUT / "fig_quant3_abs6c.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig_quant3_abs6c.png", bbox_inches="tight", dpi=150)
    plt.close(fig)
    (OUT / "fig_quant3_abs6c.json").write_text(json.dumps(info, indent=1, default=str))
    for key, *_ in PANELS:
        print(key, "off:", [m for m in info[key] if info[key][m].get("off_scale")],
              "stars:", [TICK[m] for m, s in info["stars"][key].items() if s[0]],
              "outliers:", {TICK[m]: len(d.get("outliers", [])) for m, d in info[key].items() if d.get("outliers")})
        bad = {m: c for m, c in info["table_check"][key].items() if c and not c["ok"]}
        if bad:
            print("  TABLE MISMATCH", bad)


if __name__ == "__main__":
    main()
