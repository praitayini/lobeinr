"""Fig 3 (quantitative) with the new model: LobeINR = A2 (learned per-shell noise), the paper's model = "LobeINR (fixed)",
-LL = A2 -LL (learned noise, lobe layer off). Same layout / style as fig_quant3.py.
(a)-(e) paired per-voxel / per-fixel differences vs A2 in hcp_sub102816 (old methods from the earlier extraction cache
quant3p_<S>.npz, A2 / A2 -LL extracted here with fig_quant3.extract's code); (f) bundle Dice: paired per-bundle
differences vs A2 in the same subject, final tracking protocol (results/<S>/sp6/<m>/tracto_final.json, tdi_dice_per_bundle). (g)-(h) primary endpoints = frontier areas over the band 0.30-0.55 false fixels / WM voxel
(heldout_lsn/code/analyze.py): (g) all weak, full reference (E1 vs INR, E3 vs LobeINR fixed), (h) weak 45-60 deg,
consensus (reliable) reference (E2). (i)-(j) the recall-false-fixel curves of the two endpoints, subject mean, band shaded.
Usage: fig_quant3_a2.py [--recompute] [--check]
"""
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "fig12"))
sys.path.insert(0, str(HERE))   # phase-2 analyze.py stand-in
import analyze as AN  # noqa: E402
import style as _style  # noqa: E402
from style import GREY, darker  # noqa: E402
from common import MP, load, plt, save, subjects  # noqa: E402

S, T = "hcp_sub102816", "sp6"
REF = "a2"
MS = ["msmt_csd", "nesh", "nodf", "inr_msmtcsd", "shorepred", "a2ll", "r2b", "a2"]
OTHERS = [m for m in MS if m != REF]
LAB = {"msmt_csd": "MSMT-CSD (MSMT)", "nesh": "NeSH", "nodf": "NODF", "inr_msmtcsd": "INR-MSMT-CSD (INR)",
       "shorepred": "SHOREPred (supervised, SP†)", "a2ll": "LobeINR − lobe layer (−LL)", "r2b": "LobeINR (fixed)",
       "a2": "LobeINR (Ours)"}
SHORT = {"msmt_csd": "MSMT", "nesh": "NeSH", "nodf": "NODF", "shorepred": "SP†", "inr_msmtcsd": "INR", "a2ll": "−LL",
         "r2b": "Fixed", "a2": "Ours"}
AKEY = {"a2": "A2", "a2ll": "A2-LL", "r2b": "LobeINR", "tw40": "-LL", "inr_msmtcsd": "INR-MSMT-CSD", "msmt_csd": "MSMT-CSD",
        "nesh": "NeSH", "nodf": "NODF", "shorepred": "SHOREPred"}
KIND = {"a2": ("mine", "a2"), "a2ll": ("mine", "a2ll")}
# paper palette: baselines red family, neural fields blue; learned-noise LobeINR takes the paper's LobeINR blues,
# the fixed-noise paper model a teal (same family as the ablation figure)
FIXED, FIXED_LL = "#2f8a8a", "#93c9c4"
QCOL = dict(_style.METHOD, a2=_style.METHOD["r2b"], a2ll=_style.METHOD["tw40"], r2b=FIXED, tw40=FIXED_LL)
LINE = dict(_style.LINE, a2=_style.LINE["r2b"], a2ll=_style.LINE["tw40"], r2b=FIXED, tw40=FIXED_LL)
QMK = {"inr_msmtcsd": "^", "a2ll": "s", "r2b": "D"}
BAND = (0.30, 0.55)

import os as _os  # noqa: E402
import matplotlib as _mpl  # noqa: E402
FS = float(_os.environ.get("FSV", 7.4))
_mpl.rcParams.update({"font.size": FS, "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS, "axes.titlesize": FS,
                      "axes.labelsize": FS})
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": [_style.FONT, "Liberation Sans", "DejaVu Sans"], "font.size": FS})
CACHE_OLD = MP / "plots/work" / f"quant3p_{S}.npz"
CACHE_NEW = MP / "plots/work" / f"quant3p_n10_{S}.npz"


def edge(c, f=0.72):
    return darker(c, f)


def L(p):
    return np.asarray(nib.load(str(p)).dataobj, dtype=np.float32)


def extract(meths, cache):
    """fig_quant3.extract (earlier version), unchanged except for the method list and the output file."""
    sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "evaluation"), str(Path(__file__).resolve().parents[2] / "shared/needlet_v14")]
    from fixel_val_v14 import match, MAXF

    def fixels(fod, mask, out):
        """Read-only copy of fixel_val_v14.fixels' loading half: never rebuilds or removes the shared phase-2 cache."""
        assert (out / "index.nii").exists() and (out / ".strides_ok").exists(), f"no fixel cache: {out}"
        m = nib.load(str(mask)).get_fdata() > 0
        idx = np.asarray(nib.load(str(out / "index.nii")).dataobj)[m]
        d = np.asarray(nib.load(str(out / "directions.nii")).dataobj, np.float32).reshape(-1, 3)
        afd = np.asarray(nib.load(str(out / "afd.nii")).dataobj, np.float32).reshape(-1)
        V = idx.shape[0]
        D = np.zeros((V, MAXF, 3), np.float32); A = np.zeros((V, MAXF), np.float32)
        cnt = idx[:, 0].astype(int)
        assert cnt.max(initial=0) <= MAXF
        for j in range(MAXF):
            sel = cnt > j
            o = idx[sel, 1].astype(int) + j
            D[sel, j], A[sel, j] = d[o], afd[o]
        order = np.argsort(-A, 1)
        return {"dirs": np.take_along_axis(D, order[..., None], 1), "afd": np.take_along_axis(A, order, 1), "count": cnt}
    ROOT = MP.parent
    R = ROOT / "data_v14" / S / "ref"
    C = MP / "eval/work/score/common" / S
    mask = L(C / "signal_mask.nii.gz") > 0
    fa_r, md_r = L(C / "ref_dti_floor/fa.nii.gz"), L(C / "ref_dti_floor/md.nii.gz")
    wm = mask & (fa_r > 0.2)
    D = MP / "data" / S / "staged" / T
    bval = np.loadtxt(D / "dwmri.bval")
    test = np.array([int(x) for x in (D / "test_indices_sp6.txt").read_text().replace("\n", ",").split(",") if x.strip()])
    b0 = np.where(bval < 50)[0]
    meas = L(D / "dwmri.nii.gz")
    s0 = np.maximum(meas[..., b0].mean(-1), 50)[wm]
    cols = {sh: test[np.abs(bval[test] - sh) < 100] for sh in (1000, 2000, 3000)}
    G = {sh: meas[wm][:, c] / s0[:, None] for sh, c in cols.items()}
    del meas
    refsh = L(R / "fod/wmfod.nii.gz")[wm][:, :45]
    ref_fx = fixels(R / "fod/wmfod.nii.gz", R / "wm_mask_fa02.nii.gz", MP / "eval/work/ref_fixels" / S)
    out = {}
    for m in meths:
        P = L(MP / "runs" / S / T / m / "predicted_full.nii.gz")[wm] if (MP / "runs" / S / T / m / "predicted_full.nii.gz").exists() else None
        if P is not None:
            for sh, c in cols.items():
                Pv = P[:, c] / s0[:, None]
                out[f"{m}_nrmse{sh}"] = np.sqrt(((Pv - G[sh]) ** 2).sum(1) / np.maximum((G[sh] ** 2).sum(1), 1e-12))
            del P
        W = MP / "eval/work" / S / T / m
        out[f"{m}_dfa"] = np.abs(L(W / "dti/fa.nii.gz")[wm] - fa_r[wm])
        out[f"{m}_dmd"] = 1e3 * np.abs(L(W / "dti/md.nii.gz")[wm] - md_r[wm])
        ms = L(W / "refit_brain/fod.nii.gz")[wm][:, :45]
        na, nb = np.linalg.norm(refsh, axis=1), np.linalg.norm(ms, axis=1)
        out[f"{m}_acc"] = np.where((na > 1e-8) & (nb > 1e-8), (refsh * ms).sum(1) / np.maximum(na * nb, 1e-12), np.nan)
        met = fixels(W / "refit_brain/fod.nii.gz", R / "wm_mask_fa02.nii.gz", W / "f2f_refit_default")
        mi, ma = match(ref_fx["dirs"], ref_fx["afd"] > 0, met["dirs"], met["afd"] > 0)
        mi_, ma_ = np.asarray(mi), np.asarray(ma, dtype=np.float32)
        refv = np.asarray(ref_fx["afd"]) > 0
        out[f"{m}_ang"] = ma_[mi_ >= 0]
        out[f"{m}_angref"] = np.where(mi_ >= 0, ma_, np.nan)[refv]
        print("extracted", m, flush=True)
    np.savez(cache, **out)


HIGHER = {"acc", "dice"}


def paired_diff(z, key, m):
    """Per-voxel (fixel; bundle for Dice) paired difference, oriented so > 0 = Ours (A2) better."""
    if key == "dice":
        a, b = z[f"{m}_dicemap"], z[f"{REF}_dicemap"]
        ks = sorted(k for k in a if k in b and a[k] is not None and b[k] is not None)
        return np.array([b[k] - a[k] for k in ks])
    if key == "ang":
        a, b = z[f"{m}_angref"], z[f"{REF}_angref"]
        ok = np.isfinite(a) & np.isfinite(b)
        return a[ok] - b[ok]
    a, b = z[f"{m}_{key}"], z[f"{REF}_{key}"]
    ok = np.isfinite(a) & np.isfinite(b)
    return (b[ok] - a[ok]) if key in HIGHER else (a[ok] - b[ok])


def style(ax):
    ax.tick_params(labelsize=FS, length=2, width=0.5, pad=1.5)
    ax.yaxis.set_major_locator(plt.MaxNLocator(4))
    for s in ("left", "bottom"):
        ax.spines[s].set_linewidth(0.5)
    ax.grid(axis="y", alpha=0.25, lw=0.4)


def boxes(ax, key, z, title):
    vals = {m: paired_diff(z, key, m) for m in OTHERS}
    ns = {m: (len(v), float(np.median(v)), float(np.mean(v))) for m, v in vals.items()}
    allv = np.concatenate([v for m, v in vals.items() if m != "nodf" and len(v)])
    lo, hi = np.percentile(allv, [3, 97]); pad = 0.12 * (hi - lo)
    lo, hi = min(lo - pad, -pad), max(hi + pad, pad)
    ax.set_ylim(lo, hi)
    ax.axhline(0, color="#333", lw=0.6, zorder=1)
    for k, m in enumerate(OTHERS):
        v, c = vals[m], QCOL[m]
        q5, q25, q50, q75, q95 = np.percentile(v, [5, 25, 50, 75, 95])
        if q25 > hi or q75 < lo or not lo <= q50 <= hi:   # off scale (median outside the axis): arrow at the edge
            y = hi if q50 > hi else lo
            ax.annotate("", xy=(k, y), xytext=(k, y - np.sign(y) * 0.18 * (hi - lo)),
                        arrowprops=dict(arrowstyle="-|>", color=edge(c), lw=0.9, mutation_scale=7), annotation_clip=False)
            continue
        ax.add_patch(plt.Rectangle((k - 0.34, q25), 0.68, q75 - q25, fc=c, ec=edge(c), lw=0.7, zorder=3))
        ax.plot([k - 0.34, k + 0.34], [q50] * 2, color=edge(c, 0.5), lw=1.1, zorder=4)
        ax.plot([k, k], [max(q5, lo), q25], color=edge(c), lw=0.7, zorder=2); ax.plot([k, k], [q75, min(q95, hi)], color=edge(c), lw=0.7, zorder=2)
        ax.plot([k], [np.mean(v)], "o", ms=3.0, mfc="white", mec="#222", mew=0.5, zorder=5)
    ax.set_xlim(-0.6, len(OTHERS) - 0.4)
    ax.set_xticks(range(len(OTHERS)), [SHORT[m] for m in OTHERS], fontsize=FS, rotation=35, ha="right")
    ax.tick_params(axis="x", length=1.5, pad=1)
    ax.set_title(title, loc="left", fontsize=FS, color=GREY, pad=3)
    style(ax)
    if key in ("nrmse3000", "acc"):
        ax.set_ylabel("↑ Ours better", fontsize=FS, color=GREY, labelpad=1)
    return ns


def placeholder(ax, title):
    ax.set_xlim(-0.6, len(OTHERS) - 0.4); ax.set_ylim(0, 1)
    ax.set_xticks(range(len(OTHERS)), [SHORT[m] for m in OTHERS], fontsize=FS, rotation=35, ha="right")
    ax.set_yticks([])
    ax.tick_params(axis="x", length=1.5, pad=1)
    ax.add_patch(plt.Rectangle((-0.6, 0), len(OTHERS) - 0.4 + 0.6, 1, fc="#f6f7f8", ec="#d3d8dc", hatch="////", lw=0, zorder=0))
    ax.text(0.5, 0.5, "PLACEHOLDER\ntractography pending", transform=ax.transAxes, ha="center", va="center", fontsize=FS,
            color="#b03a2e", fontweight="bold", bbox=dict(fc="white", ec="#b03a2e", lw=0.6, boxstyle="round,pad=0.3"))
    ax.set_title(title, loc="left", fontsize=FS, color=GREY, pad=3)
    for s in ("left", "bottom"):
        ax.spines[s].set_linewidth(0.5)


def curves_all(subs):
    C = {}
    for m in MS:
        kind, run = KIND.get(m, ("paper", m))
        C[m] = {s: AN.curves("S1", s, kind, run) for s in subs}
    return C


def paired(ax, vals, title, comps):
    order = ["inr_msmtcsd", "r2b", "a2ll", "a2", "msmt_csd", "nesh", "nodf", "shorepred"]
    subs = list(vals[REF])
    xs = np.arange(len(order))
    for s in subs:
        ys = [vals[m].get(s) for m in order]
        ax.plot(xs, [np.nan if y is None else y for y in ys], color="#d0d0d0", lw=0.6, zorder=1)
        ax.plot(xs[:4], [np.nan if y is None else y for y in ys[:4]], color="#555", lw=1.0, zorder=2)
        for x, m, y in zip(xs, order, ys):
            if y is not None:
                ax.plot([x], [y], QMK.get(m, "o"), ms=3.4 if m not in QMK else 3.0, mfc=LINE[m], mec=edge(QCOL[m]), mew=0.5, zorder=3)
    cnt = {}
    for c in comps:
        cnt[c] = (sum(vals[REF][s] > vals[c][s] for s in subs), len(subs))
    ax.set_xticks(xs, [SHORT[m] for m in order], rotation=60, ha="right", rotation_mode="anchor", fontsize=FS)
    ax.tick_params(axis="x", length=1.5, pad=1)
    ax.set_xlim(-0.5, len(order) - 0.5)
    ax.set_title(title, loc="left", fontsize=FS, color=GREY, pad=3)
    txt = "Ours higher\n" + "\n".join(f"vs {SHORT[c]}: {cnt[c][0]}/{cnt[c][1]}" for c in comps)
    ax.text(0.03, 0.03, txt, transform=ax.transAxes, ha="left", va="bottom", fontsize=FS - 0.4, color=GREY, linespacing=1.1)
    style(ax)
    return cnt


def main():
    if "--recompute" in sys.argv or not CACHE_NEW.exists():
        extract(MS, CACHE_NEW)
    if "--check" in sys.argv:   # the extraction here vs the earlier cache, for the paper model
        chk = MP / "plots/work" / f"quant3p_check_r2b_{S}.npz"
        if not chk.exists():
            extract(["r2b"], chk)
        zo, zc = np.load(CACHE_OLD), np.load(chk)
        for k in zc.files:
            a, b = zo[k], zc[k]
            print("check", k, a.shape == b.shape and np.allclose(a, b, equal_nan=True), flush=True)
    z = dict(np.load(CACHE_NEW))
    for m in MS:   # bundle Dice, final tracking protocol (one tractogram per method)
        z[f"{m}_dicemap"] = json.loads((MP / "results" / S / T / m / "tracto_final.json").read_text())["tdi_dice_per_bundle"]
    fig = plt.figure(figsize=(6.0, 5.6))
    g0 = fig.add_gridspec(3, 1, hspace=0.62, left=0.08, right=0.995, top=0.962, bottom=0.165)
    rA = g0[0].subgridspec(1, 3, wspace=0.32)
    rB = g0[1].subgridspec(1, 3, wspace=0.32)
    r2 = g0[2].subgridspec(1, 4, width_ratios=[1.3, 1.3, 1, 1], wspace=0.42)
    info = {"reference_method": "a2 (LobeINR, learned per-shell noise)", "band": BAND}
    for k, (key, t) in enumerate((("nrmse3000", "(a) NRMSE"), ("dfa", "(b) |ΔFA|"), ("dmd", "(c) |ΔMD|"),
                                  ("acc", "(d) ACC"), ("ang", "(e) Angle (°)"), ("dice", "(f) Dice"))):
        ax = fig.add_subplot((rA if k < 3 else rB)[0, k % 3])
        info[key] = boxes(ax, key, z, t)

    subs = subjects("heldout")
    C = curves_all(subs)
    area = {m: {} for m in MS}
    for m in MS:
        for s in subs:
            c = C[m][s]
            if c is None:
                continue
            area[m].setdefault("full", {})[s] = AN.area(c["full"], "weak all", BAND)
            if "cons" in c:
                area[m].setdefault("cons", {})[s] = AN.area(c["cons"], "weak 45-60", BAND)
    vg = {m: area[m].get("full", {}) for m in MS}
    vh = {m: area[m].get("cons", {}) for m in MS}
    info["g_area_full_weak_all"] = {m: {"mean": float(np.mean(list(v.values()))), "n": len(v), "per_subject": v} for m, v in vg.items()}
    info["h_area_cons_45_60"] = {m: {"mean": float(np.mean(list(v.values()))), "n": len(v), "per_subject": v} for m, v in vh.items()}
    info["g_counts"] = paired(fig.add_subplot(r2[0, 0]), vg, "(g) Area, weak ↑", ["inr_msmtcsd", "r2b"])
    info["h_counts"] = paired(fig.add_subplot(r2[0, 1]), vh, "(h) Area, 45–60°, reliable ↑", ["inr_msmtcsd"])
    info["curve_n"] = {}
    for j, (ref, cls, title, yl) in enumerate((("full", "weak all", "(i) Weak", "weak 2nd-fiber recall"),
                                               ("cons", "weak 45-60", "(j) 45–60°, reliable", None))):
        ax = fig.add_subplot(r2[0, 2 + j])
        ax.axvspan(*BAND, color="#e8ecef", zorder=0, lw=0)
        for m in MS:
            cs = [C[m][s][ref] for s in subs if C[m][s] is not None and ref in C[m][s] and C[m][s][ref].get(cls) is not None]
            if not cs:
                continue
            info["curve_n"][f"{m}_{ref}"] = len(cs)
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
    info["n_per_method"] = nsub

    def lab(m):
        return LAB[m] + (f", n={nsub[m]}" if nsub[m] < len(subs) else "")
    hs = [(Patch(fc=QCOL[m], ec=edge(QCOL[m]), lw=0.7), Line2D([], [], marker=QMK[m], ls="none", ms=3.4, mfc=LINE[m], mec=edge(QCOL[m]), mew=0.6))
          if m in QMK else Patch(fc=QCOL[m], ec=edge(QCOL[m]), lw=0.7) for m in MS]
    fig.legend(handles=hs, labels=[lab(m) for m in MS], handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)}, loc="lower center",
               ncol=3, fontsize=FS, frameon=False, handletextpad=0.4, columnspacing=0.9, bbox_to_anchor=(0.5, 0.0))
    save(fig, "fig_quant3")
    (MP / "plots/out/fig_quant3.json").write_text(json.dumps(info, indent=1, default=str))
    print(json.dumps({k: v for k, v in info.items() if not k.startswith(("g_area", "h_area"))}, default=str))
    print({m: round(info["g_area_full_weak_all"][m]["mean"], 4) for m in MS}, {m: round(info["h_area_cons_45_60"][m]["mean"], 4) for m in MS})


if __name__ == "__main__":
    main()
