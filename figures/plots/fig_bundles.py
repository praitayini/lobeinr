"""Appendix tractography figure, panel (b): box plots of per-bundle TDI Dice over bundles x held-out subjects per category (tracto.json tdi_dice_per_bundle, mean over tracking
repeats), averaged over the held-out subjects that have every method's tracking; one dot per bundle and method, bundles
grouped by TractSeg category. Methods whose tracking does not cover every subject are left out (listed in the json).
Also writes fig_single1000 (old fig6 panel d: b=1000-only ACC vs false fixels) for the single-shell appendix.
Usage: fig_bundles.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "fig12"))
from style import GREY, METHOD  # noqa: E402
import common  # noqa: E402

from style import LINE as _L2
common.COLORS.update({k: v for k, v in _L2.items() if k in common.COLORS})
from common import MP, load, plt, save, subjects  # noqa: E402
import style as _style  # noqa: E402
import fig6  # noqa: E402

import os as _os
import matplotlib as _mpl
FS = float(_os.environ.get('FSV', 7.4))   # every label at FS: >= 7 pt at the print width
_mpl.rcParams.update({'font.size': FS, 'xtick.labelsize': FS, 'ytick.labelsize': FS, 'legend.fontsize': FS, 'axes.titlesize': FS, 'axes.labelsize': FS})
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": [_style.FONT, "Liberation Sans", "DejaVu Sans"], "font.size": FS})
COL = dict(METHOD, shorepred="#a09060")
LAB = {"msmt_csd": "MSMT-CSD", "nesh": "NeSH", "nodf": "NODF", "inr_msmtcsd": "INR-MSMT-CSD", "shorepred": "SHOREPred†",
       "tw40": "LobeINR − lobe layer", "r2b": "LobeINR"}
MS = ["msmt_csd", "nesh", "nodf", "inr_msmtcsd", "shorepred", "tw40", "r2b"]


def category(b):
    if b.startswith(("CC", "CA")):
        return "Commissural"
    if b.startswith(("AF", "SLF", "ILF", "IFO", "UF", "MLF")):
        return "Association"
    if b.startswith(("CG", "FX")):
        return "Limbic"
    if b.startswith(("ICP", "MCP", "SCP")):
        return "Cerebellar"
    return "Projection"


CATS = ["Association", "Commissural", "Limbic", "Projection", "Cerebellar"]


def main():
    from style import LINE, darker
    SHORT = {"msmt_csd": "MSMT", "nesh": "NeSH", "nodf": "NODF", "shorepred": "SP†", "inr_msmtcsd": "INR", "tw40": "−LL", "r2b": "Ours"}
    ORD = ["msmt_csd", "nesh", "nodf", "inr_msmtcsd", "shorepred", "tw40", "r2b"]   # paper method order
    subs = [S for S in subjects("heldout") if load(S, "sp6", "r2b")]
    allper = {m: {S: load(S, "sp6", m, "tracto") for S in subs} for m in ORD}
    msubs = {m: [S for S in subs if allper[m][S] is not None] for m in ORD}   # NODF: 4 subjects, SHOREPred: 8
    per = {m: [allper[m][S] for S in msubs[m]] for m in ORD}
    rper = {m: [allper["r2b"][S] for S in msubs[m]] for m in ORD}           # LobeINR on the same subjects (paired)
    keep = [m for m in ORD if msubs[m]]
    bset = sorted(set.intersection(*[set(t["tdi_dice_per_bundle"]) for m in keep for t in per[m]]), key=lambda b: (CATS.index(category(b)), b))
    cats = [c for c in CATS if any(category(b) == c for b in bset)]
    info = {"subjects": subs, "methods": keep, "not_tracked": [m for m in ORD if m not in keep], "n_bundles": len(bset),
            "n_subjects_per_method": {m: len(msubs[m]) for m in ORD}, "raw": {}, "paired": {}}

    def box(ax, k, v, m):
        col = METHOD[m]
        q5, q25, q50, q75, q95 = np.percentile(v, [5, 25, 50, 75, 95])
        ax.add_patch(plt.Rectangle((k - 0.34, q25), 0.68, q75 - q25, fc=col, ec=darker(col), lw=0.7, zorder=3))
        ax.plot([k - 0.34, k + 0.34], [q50] * 2, color=darker(col, 0.5), lw=1.1, zorder=4)
        ax.plot([k, k], [q5, q25], color=darker(col), lw=0.7, zorder=2); ax.plot([k, k], [q75, q95], color=darker(col), lw=0.7, zorder=2)
        ax.plot([k], [np.mean(v)], "o", ms=3.0, mfc="white", mec="#222", mew=0.5, zorder=5)
        return float(q50)

    for mode in ("raw", "paired"):
        ms = [m for m in ORD if m != "r2b"] if mode == "paired" else ORD
        fig, axs = plt.subplots(1, len(cats), figsize=(6.0, 2.35), sharey=True, gridspec_kw=dict(wspace=0.08))
        for ax, c in zip(axs, cats):
            bs = [b for b in bset if category(b) == c]
            for k, m in enumerate(ms):
                if m not in keep:
                    ax.text(k, 0.5, "n/a", transform=ax.get_xaxis_transform(), ha="center", rotation=90, fontsize=FS, color=GREY)
                    continue
                if mode == "raw":
                    v = np.array([t["tdi_dice_per_bundle"][b] for t in per[m] for b in bs])
                else:
                    v = np.array([to["tdi_dice_per_bundle"][b] - t["tdi_dice_per_bundle"][b] for t, to in zip(per[m], rper[m]) for b in bs])
                info[mode].setdefault(c, {})[m] = {"n": int(len(v)), "median": box(ax, k, v, m)}
            if mode == "paired":
                ax.axhline(0, color="#333", lw=0.6, zorder=1)
            ax.set_xticks(range(len(ms)), [SHORT[m] + (f" ({len(msubs[m])})" if len(msubs[m]) < len(subs) else "") for m in ms],
                          rotation=45, ha="right", fontsize=FS)
            ax.tick_params(axis="x", length=1.5, pad=1)
            ax.set_xlim(-0.6, len(ms) - 0.4)
            ax.set_title(f"{c} ({len(bs)})", fontsize=FS, color=GREY, pad=2)
            ax.grid(axis="y", alpha=0.25, lw=0.4)
            for s_ in ("top", "right"):
                ax.spines[s_].set_visible(False)
        axs[0].set_ylabel("Bundle TDI Dice" if mode == "raw" else "LobeINR − method Dice\n↑ LobeINR better", fontsize=FS)
        fig.subplots_adjust(left=0.1, right=0.995, top=0.88, bottom=0.25)
        save(fig, "fig_bundles" if mode == "raw" else "fig_bundles_paired")
    (MP / "plots/out/fig_bundles.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: info[k] for k in ("methods", "not_tracked", "n_bundles")}))
    single1000()


def single1000():
    """Single shell b=1000 (ss1000), held-out subjects: ACC (l>=0) vs false fixels per WM voxel; small points: subjects,
    large: mean +- SD; paper palette and method order, legend instead of point labels. NODF's mean +- SD is drawn per lambda
    group (its Bayesian-optimisation lambda_c < or >= 1e-5), not pooled, because its subjects form two clusters."""
    from style import LINE, METHOD
    ms = [("msmt_csd", "msmt_csd", "MSMT-CSD"), ("nesh", "nesh", "NeSH"), ("nodf", "nodf", "NODF"),
          ("inr_msmtcsd_ss", "inr_msmtcsd", "INR-MSMT-CSD"), ("shorepred", "shorepred", "SHOREPred†"),
          ("tw40_ss", "fixedll", "LobeINR (fixed)\n− lobe layer"), ("r2b_ss", "fixed", "LobeINR (fixed)"), ("a2", "r2b", "LobeINR")]   # the rows of Table 4
    plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": _style.FONT, "mathtext.it": f"{_style.FONT}:italic",
                         "mathtext.bf": f"{_style.FONT}:bold", "mathtext.sf": _style.FONT})   # maths in Nimbus Sans, not Computer Modern
    f2 = plt.figure(figsize=(float(_os.environ.get("W1000", 4.6)), 2.3))
    a2 = f2.add_axes([0.12, 0.2, 0.5, 0.75])
    info = {}
    for run, col, lab in ms:
        pts = []
        for S in subjects("heldout"):
            sm = (load(S, "ss1000", run) or {}).get("summary", {})
            if sm.get("acc_l0") is not None and sm.get("wm_false") is not None:
                pts.append((sm["wm_false"], sm["acc_l0"]))
        info[run] = len(pts)
        if not pts:
            continue
        x, y = np.array(pts).T
        a2.scatter(x, y, s=5, color=METHOD[col], alpha=0.6, lw=0)
        if run == "nodf":
            info["nodf_groups"] = nodf_groups(a2, x, y, [S for S in subjects("heldout") if (load(S, "ss1000", run) or {}).get("summary", {}).get("acc_l0") is not None
                                                          and load(S, "ss1000", run)["summary"].get("wm_false") is not None], LINE[col], METHOD[col], lab)
            continue
        a2.errorbar(x.mean(), y.mean(), xerr=x.std(ddof=1) if len(x) > 1 else None, yerr=y.std(ddof=1) if len(y) > 1 else None,
                    fmt="o", ms=4, color=LINE[col], mfc=METHOD[col], mec=LINE[col], mew=0.6, lw=0.8, label=f"{lab} (n={len(x)})")
    a2.set_xlabel("False fixels / WM voxel", fontsize=FS)
    a2.set_ylabel("ACC (ℓ ≥ 0)", fontsize=FS)
    a2.tick_params(labelsize=FS)
    for s_ in ("top", "right"):
        a2.spines[s_].set_visible(False)
    a2.legend(frameon=False, fontsize=FS, loc="center left", bbox_to_anchor=(1.02, 0.5), handletextpad=0.3, borderaxespad=0)
    save(f2, "fig_single1000")
    print("single1000", json.dumps(info))


def nodf_groups(ax, x, y, subs, line, fill, lab):
    """NODF on ss1000: mean +- SD per lambda group (lambda_c < 1e-5 / >= 1e-5), each labelled with its lambda range and n."""
    lam = np.array([json.loads((MP / "runs" / S / "ss1000" / "nodf" / "shells" / "info_b1000.json").read_text())["lambda_c"] for S in subs])
    out = {}
    for g, sel in (("low", lam < 1e-5), ("high", lam >= 1e-5)):
        if not sel.any():
            continue
        xs, ys = x[sel], y[sel]
        ax.errorbar(xs.mean(), ys.mean(), xerr=xs.std(ddof=1) if len(xs) > 1 else None, yerr=ys.std(ddof=1) if len(ys) > 1 else None,
                    fmt="D", ms=3.6, color=line, mfc=fill, mec=line, mew=0.6, lw=0.8,
                    label=(f"{lab} (n={len(x)})" + (", by λ group" if (lam < 1e-5).any() and (lam >= 1e-5).any() else "")) if g == "low" else None)
        lo, hi = lam[sel].min(), lam[sel].max()
        txt = f"λ ≤ {fmt_pow(hi)}" if g == "low" else f"λ {fmt_pow(lo)}–{fmt_pow(hi)}"
        at, off, kw = (((xs.max(), ys.mean()), (6, 0), dict(va="center", ha="left")) if g == "low"
                       else ((xs.mean(), ys.max()), (0, 5), dict(va="bottom", ha="center")))   # high group: above, clear of the legend
        ax.annotate(f"NODF, {txt} (n={int(sel.sum())})", at, xytext=off, textcoords="offset points", fontsize=FS, color=line, **kw)
        out[g] = {"n": int(sel.sum()), "lambda_c": [float(v) for v in lam[sel]], "mean_false": float(xs.mean()), "mean_acc": float(ys.mean())}
    return out


def fmt_pow(v):
    """1.8e-05 -> mathtext 1.8x10^-5, 1e-06 -> 10^-6."""
    m, e = f"{v:.1e}".split("e")
    return f"$10^{{{int(e)}}}$" if m == "1.0" else f"${m}\\times10^{{{int(e)}}}$"


if __name__ == "__main__":
    main()
