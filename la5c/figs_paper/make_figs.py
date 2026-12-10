"""MIDL paper figures for the LA5c clinical cohort (RESULTS.md sections 7-8), from whatever subjects are scored at run time.
Subjects = rows of full_cohort_subjects.tsv whose 5 per-subject JSONs exist and parse (same rule as
scripts/ext/12_ext_cohort.py). Group statistics reuse groupstats.perms / groupstats.bh / groupstats_ext.group_test with the
section-8 main model: y ~ group + age + sex + scanner, CONTROL = all controls of both scanners, same subject order.
Style (palette, font, darker) is imported from figures/plots/fig12/style.py; the look follows midl_paper/plots/fig_quant3.py.
  fig_a_claims   per-subject absolute values, baseline / INR / LobeINR (box = IQR, line = median, dots = subjects, grey lines
                 pair each subject across methods): false fixels / WM voxel, WM FA abs error, fODF ACC
  fig_b_groups   patient - CONTROL adjusted d with 95% CI (t-based: d +- t_crit * d / t) per JHU ROI, reference and the
                 three methods; filled marker = permutation p < 0.05; shaded row = reference p < 0.05; dagger = reference
                 q < 0.05. Patient groups with fewer than --min-n scored subjects are left out.
  fig_main       full-width main-text figure: (a) false fixels per subject, (b) the fig_b forest plot
  summary.json / summary.md   the numbers behind the figures, plus a check against ext/ext_cohort_tier1.json
Usage: . scripts/env.sh && nice -n 19 $PY figs_paper/make_figs.py [--min-n 8]"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True   # never write __pycache__ into the shared midl_paper tree
L = Path(os.environ["L"])
STYLE = Path(__file__).resolve().parents[2] / "figures/plots/fig12"
sys.path.insert(0, str(STYLE))
from style import ACCENT, FONT, GREY, LINE, METHOD, PANEL, darker  # noqa: E402
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ext"))
import cohort  # noqa: E402
import groupstats as gs  # noqa: E402
import groupstats_ext as gx  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--min-n", type=int, default=8, help="minimum scored patients to show a group (12_ext_cohort.py default)")
A = ap.parse_args()
OUT = Path(os.environ["FIG_OUT"])
W = L / "full/n06_d0"
RUN = "r2b_ss_steps"
ROIS = ("CC_genu", "CC_body", "CC_splenium", "fornix", "ALIC", "ACR")
ROI_LAB = {"CC_genu": "CC genu", "CC_body": "CC body", "CC_splenium": "CC splenium", "fornix": "Fornix", "ALIC": "ALIC", "ACR": "ACR"}
PATS = ("SCHZ", "BIPOLAR", "ADHD")
GROUPS = ("CONTROL", *PATS)
SHORTG = {"SCHZ": "SCHZ", "BIPOLAR": "BP", "ADHD": "ADHD"}

FS = 7.4   # every label at FS (fig_quant3.py)
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": [FONT, "Liberation Sans", "DejaVu Sans"], "font.size": FS,
                     "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS, "axes.titlesize": FS, "axes.labelsize": FS,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "savefig.dpi": 400})
# method keys of the group JSONs -> paper style keys
SK = {"ref": "reference", "dti": "msmt_csd", "csd": "msmt_csd", "inr": "inr_msmtcsd", "lobeinr": "r2b"}
FILL = {k: METHOD[v] for k, v in SK.items()}
LN = {k: LINE[v] for k, v in SK.items()}
FILL["ref"] = LN["ref"] = ACCENT   # reference drawn in the style accent green in the LA5c figures
METH = (("ref", "Reference (38 dir)"), ("dti", "6-dir DTI / CSD"), ("inr", "INR-MSMT-CSD"), ("lobeinr", "LobeINR (fixed)"))


def j(p):
    return json.loads(Path(p).read_text())


def paths(s):
    return (W / s / f"score/metrics_{RUN}.json", W / s / f"score/claims_{RUN}.json", W / s / f"score/claims_consensus38h_{RUN}.json",
            W / s / f"score/groupdiff_{RUN}_cov.json", L / "ref_halves38" / s / "halves.json")


info = {x["id"]: x for x in cohort.subjects()}
target = {g: sum(x["diagnosis"] == g for x in info.values()) for g in GROUPS}
ids, M, C, G = [], {}, {}, {}
for s in info:
    p = paths(s)
    if not all(q.exists() for q in p):
        continue
    try:
        m_, c_, _, g_, _ = (j(q) for q in p)
    except (json.JSONDecodeError, OSError):
        print(f"skip {s}: unreadable JSON (being relayed?)", file=sys.stderr)
        continue
    ids.append(s)
    M[s], C[s], G[s] = m_, c_, g_
dx = {s: info[s]["diagnosis"] for s in ids}
scn = {s: info[s]["scanner"] for s in ids}
n_grp = {g: sum(dx[s] == g for s in ids) for g in GROUPS}
n_cell = {f"{g} {sc}": sum(dx[s] == g and scn[s] == sc for s in ids) for g in GROUPS for sc in ("35426", "35343")}
print(f"{len(ids)} scored subjects:", n_grp)
summary = {"n_subjects": len(ids), "n_group": n_grp, "n_target": target, "n_group_scanner": n_cell, "subjects": ids,
           "run": RUN, "fig_a": {}, "fig_b": {}}


FONT_ISSUES = []


def check_fonts(fig, name):
    """Every visible text element must use style.FONT at FS (fig_quant3.py convention)."""
    from matplotlib.text import Text
    for t in fig.findobj(Text):
        if t.get_visible() and t.get_text().strip() and (t.get_fontname() != FONT or abs(t.get_fontsize() - FS) > 1e-6):
            FONT_ISSUES.append(f"{name}: {t.get_text()!r} {t.get_fontname()} {t.get_fontsize()}")


def save(fig, name):
    fig.canvas.draw()
    check_fonts(fig, name)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}")   # fixed canvas (no tight bbox): the width stays at print width
    plt.close(fig)


def style(ax):
    ax.tick_params(labelsize=FS, length=2, width=0.5, pad=1.5)
    for s in ("left", "bottom"):
        ax.spines[s].set_linewidth(0.5)


# ---------------------------------------------------------------- Fig A data: per-subject paired differences
v = lambda f: np.array([f(s) for s in ids], float)  # noqa: E731
PANELS = [  # key, title, higher is better, LobeINR, baselines (style key, tick label, values)
    ("false", "False fixels / WM voxel", False, v(lambda s: C[s]["default"]["lobeinr"]["wm_false"]),
     (("csd", "CSD", v(lambda s: C[s]["default"]["csd6"]["wm_false"])), ("inr", "INR", v(lambda s: C[s]["default"]["inr"]["wm_false"])))),
    ("fa_mae", "WM FA abs. error", False, v(lambda s: M[s]["fa_mae"]["lobeinr"]),
     (("dti", "DTI", v(lambda s: M[s]["fa_mae"]["dti6"])), ("inr", "INR", v(lambda s: C[s]["inr_extras"]["fa_mae"])))),
    ("acc", "fODF ACC", True, v(lambda s: M[s]["fodf_acc"]["lobeinr"]),
     (("csd", "CSD", v(lambda s: M[s]["fodf_acc"]["csd6"])), ("inr", "INR", v(lambda s: C[s]["inr_extras"]["fodf_acc"])))),
]
for key, title, hb, lob, bases in PANELS:
    res = {"higher_is_better": hb, "difference": "LobeINR - baseline", "lobeinr_mean": float(lob.mean())}
    for k, lab, oth in bases:
        d = lob - oth
        wins = int(np.sum(d > 0) if hb else np.sum(d < 0))
        p = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
        res[lab] = {"baseline_mean": float(oth.mean()), "diff_mean": float(d.mean()), "diff_median": float(np.median(d)),
                    "diff_q25_q75": [float(x) for x in np.percentile(d, [25, 75])], "lobeinr_better": wins, "n": len(ids), "wilcoxon_p": p}
    summary["fig_a"][key] = res
rng = np.random.default_rng(0)
JIT = rng.uniform(-0.3, 0.3, len(ids))


def paired_panel(ax, idx, letter, counts=True):
    key, title, hb, lob, bases = PANELS[idx]
    r = summary["fig_a"][key]
    cols = [(k, lab, y) for k, lab, y in bases] + [("lobeinr", "LobeINR\n(fixed)", lob)]
    Y = np.stack([y for _, _, y in cols])
    X = np.arange(len(cols))[:, None] + JIT[None, :] * 0.6
    ax.plot(X, Y, color="#d0d0d0", lw=0.3, alpha=0.4, zorder=1)
    for x, (k, lab, y) in enumerate(cols):
        c = FILL[k]
        ax.scatter(X[x], y, s=1.6, color=LN[k], alpha=0.6, lw=0, zorder=2)
        q25, q50, q75 = np.percentile(y, [25, 50, 75])
        ax.add_patch(plt.Rectangle((x - 0.25, q25), 0.5, q75 - q25, fc=c, ec=darker(c), lw=0.7, alpha=0.85, zorder=3))
        ax.plot([x - 0.25, x + 0.25], [q50] * 2, color=darker(c, 0.5), lw=1.1, zorder=4)
    ax.set_xlim(-0.55, len(cols) - 0.45)
    ax.set_xticks(range(len(cols)), [lab for _, lab, _ in cols])
    ax.tick_params(axis="x", length=1.5, pad=1)
    ax.yaxis.set_major_locator(plt.MaxNLocator(4))
    ax.grid(axis="y", alpha=0.25, lw=0.4)
    ax.set_ylabel(title, color=GREY, labelpad=1)
    wins = ", ".join(f"{r[lab]['lobeinr_better']}/{r[lab]['n']} vs {lab}" for _, lab, _ in bases)
    head = f"({letter}) {title} {'↑' if hb else '↓'}"
    ax.set_title(f"{head}\nLobeINR (fixed) better in\n{wins}" if counts else head, loc="left", color=GREY, pad=3, linespacing=1.1)
    style(ax)


# ---------------------------------------------------------------- Fig B data: group effects (section-8 main model)
age_ = lambda sub: np.array([info[s]["age"] for s in sub], float)  # noqa: E731
sex_ = lambda sub: np.array([info[s]["sex"] == "M" for s in sub], float)  # noqa: E731
scn_ = lambda sub: np.array([scn[s] == "35343" for s in sub], float)  # noqa: E731


def contrast(pat, sub):
    g = np.array([dx[s] == pat for s in sub], float)
    P = gs.perms(len(sub))
    covs = [age_(sub), sex_(sub), scn_(sub)]
    st = {}
    for k, _ in METH:
        rows = {n: gx.group_test([G[s]["roi"][n]["fa"][k] for s in sub], g, covs, P) for n in ROIS}
        for n, q in zip(ROIS, gs.bh([rows[n]["p_perm"] for n in ROIS])):
            rows[n]["q_perm"] = q
            dof = rows[n]["n"] - 2 - rows[n]["n_cov"]
            se = abs(rows[n]["d"] / rows[n]["t"]) if rows[n]["t"] else float("nan")
            tc = stats.t.ppf(0.975, dof)
            rows[n]["d_ci95"] = [rows[n]["d"] - tc * se, rows[n]["d"] + tc * se]
        st[k] = rows
    for k in st:
        for n in ROIS:
            rb = st["ref"][n]["beta"]
            st[k][n]["beta_ratio_to_ref"] = st[k][n]["beta"] / rb if rb else float("nan")
    return st


res_b = {}
for pat in PATS:
    if n_grp[pat] >= A.min_n:
        res_b[pat] = contrast(pat, [s for s in ids if dx[s] in (pat, "CONTROL")])
    summary["fig_b"][pat] = {"n_pat": n_grp[pat], "n_con": n_grp["CONTROL"], "estimated": pat in res_b, "interim": n_grp[pat] < target[pat]}
    if pat in res_b:
        summary["fig_b"][pat]["rows"] = {n: {k: {kk: res_b[pat][k][n][kk] for kk in ("d", "d_ci95", "beta", "beta_ratio_to_ref", "t", "p",
                                                                                     "p_perm", "q_perm", "n")} for k, _ in METH} for n in ROIS}
summary["fig_b_model"] = ("FA ~ group + age + sex + scanner (OLS), patient vs all CONTROL of both scanners; d = group beta / residual SD; "
                          "95% CI = d +- t(0.975, n - 2 - n_cov) * d / t; p_perm = Freedman-Lane, 5000 permutations (groupstats.perms, "
                          "seed 0); q = BH-FDR over the 6 ROIs (groupstats.bh)")
SHOWN = [p for p in PATS if p in res_b]
_m = max([abs(c) for st in res_b.values() for rows in st.values() for r in rows.values() for c in r["d_ci95"]], default=1.0)
XLIM = float(np.ceil(_m * 10) / 10 + 0.05)       # symmetric, shared by every forest column
XT = [t for t in np.arange(-3, 3.01, 0.5) if abs(t) <= XLIM - 0.2]   # no tick label at a panel edge -> no collisions at joins
OFF = {"ref": 0.27, "dti": 0.09, "inr": -0.09, "lobeinr": -0.27}   # top to bottom: Reference, DTI, INR, LobeINR
YPOS = {n: len(ROIS) - 1 - i for i, n in enumerate(ROIS)}


def group_title(pat):
    n, t = n_grp[pat], target[pat]
    return f"{SHORTG[pat]}, n = {n}" + ("" if n == t else f" of {t}")


def forest(ax, pat, title, ylabels):
    st = res_b[pat]
    ax.axvline(0, color="#333", lw=0.6, zorder=1.8)   # above the x grid (zorder 1.5), which would otherwise lighten it unevenly
    ax.set_xlim(-XLIM, XLIM)
    ax.set_ylim(-0.55, len(ROIS) - 0.45)
    ax.set_xticks(XT, [f"{t:g}".replace("-", "−") for t in XT])
    ax.grid(axis="x", alpha=0.25, lw=0.4)
    for n in ROIS:
        y0 = YPOS[n]
        if st["ref"][n]["p_perm"] < 0.05:
            ax.axhspan(y0 - 0.45, y0 + 0.45, color=PANEL, zorder=0, lw=0)
        for k, _ in METH:
            x = st[k][n]
            lo, hi = x["d_ci95"]
            yy = y0 + OFF[k]
            ax.plot([lo, hi], [yy, yy], color=LN[k], lw=0.7, solid_capstyle="butt", zorder=2)
            sig = x["p_perm"] < 0.05
            ax.plot(x["d"], yy, "o", ms=2.4, mfc=FILL[k] if sig else "white", mec=darker(FILL[k]) if k != "ref" else FILL[k], mew=0.6, zorder=4)
            if k == "ref" and x["q_perm"] < 0.05:
                ax.text(hi + 0.04, yy, "†", va="center", ha="left", fontsize=FS, color=ACCENT)
    ax.set_yticks([YPOS[n] for n in ROIS], [ROI_LAB[n] for n in ROIS] if ylabels else [])
    ax.tick_params(axis="y", length=0)
    ax.set_title(title, loc="left", color=GREY, pad=3)
    style(ax)


# legend dagger as a path from FONT (a "$†$" mathtext marker would use the mathtext font, not FONT)
DAGGER = __import__("matplotlib.textpath", fromlist=["TextPath"]).TextPath((0, 0), "†", prop=mpl.font_manager.FontProperties(family=FONT))
DAGGER = DAGGER.transformed(mpl.transforms.Affine2D().translate(*(-DAGGER.vertices.mean(0))))


def legend_handles():
    h = [Line2D([], [], color=LN[k], lw=0.7, marker="o", ms=2.6, mfc=FILL[k], mec=darker(FILL[k]) if k != "ref" else FILL[k], mew=0.6, label=lb)
         for k, lb in METH]
    h += [Line2D([], [], ls="", marker="o", ms=2.6, mfc="white", mec="#333", mew=0.6, label="p ≥ 0.05"),
          Patch(fc=PANEL, ec="none", label="ref. p < 0.05"),
          Line2D([], [], ls="", marker=DAGGER, ms=5.5, color=ACCENT, label="ref. q < 0.05")]
    return h


XLAB = f"Adjusted d vs CONTROL (n = {n_grp['CONTROL']}), 95% CI"

# ---------------------------------------------------------------- Fig A (appendix)
fig = plt.figure(figsize=(6.3, 2.2))
gsA = fig.add_gridspec(1, 3, left=0.075, right=0.96, top=0.74, bottom=0.12, wspace=0.42)
for i, letter in enumerate("abc"):
    paired_panel(fig.add_subplot(gsA[0, i]), i, letter)
save(fig, "fig_a_claims")

# ---------------------------------------------------------------- Fig B (appendix)
if SHOWN:
    fig = plt.figure(figsize=(6.3, 2.9))
    gsB = fig.add_gridspec(1, len(SHOWN), left=0.115, right=0.99, top=0.91, bottom=0.27, wspace=0.08)
    for i, pat in enumerate(SHOWN):
        ax = fig.add_subplot(gsB[0, i])
        forest(ax, pat, f"({'abc'[i]}) {group_title(pat)}", i == 0)
    fig.text((0.115 + 0.99) / 2, 0.165, XLAB, ha="center", va="center", color=GREY)
    fig.legend(handles=legend_handles(), loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.55, -0.01),
               handletextpad=0.3, columnspacing=1.0, handlelength=1.4)
    save(fig, "fig_b_groups")

# ---------------------------------------------------------------- main-text figure: (a) false fixels, (b) forest plot
fig = plt.figure(figsize=(6.3, 2.6))
outer = fig.add_gridspec(1, 2, width_ratios=[1.25, 3.5], left=0.075, right=0.99, top=0.9, bottom=0.255, wspace=0.3)
paired_panel(fig.add_subplot(outer[0, 0]), 0, "a", counts=False)   # counts go in the caption (summary.md)
if SHOWN:
    inner = outer[0, 1].subgridspec(1, len(SHOWN), wspace=0.08)
    for i, pat in enumerate(SHOWN):
        ax = fig.add_subplot(inner[0, i])
        forest(ax, pat, ("(b) FA: " if i == 0 else "") + group_title(pat), i == 0)
    bb = outer[0, 1].get_position(fig)
    fig.text((bb.x0 + bb.x1) / 2, 0.135, XLAB, ha="center", va="center", color=GREY)
fig.legend(handles=legend_handles(), loc="lower center", ncol=7, frameon=False, bbox_to_anchor=(0.5, -0.01),
           handletextpad=0.3, columnspacing=0.9, handlelength=1.4)
save(fig, "fig_main")

# ---------------------------------------------------------------- check vs section-8 tier-1 snapshot
tier1 = L / "ext/ext_cohort_tier1.json"
if tier1.exists():
    t1 = j(tier1)
    sub = [s for s in ids if s in t1["subjects"] and dx[s] in ("SCHZ", "CONTROL")]
    if len(sub) == sum(1 for s, x in t1["subjects"].items() if x["diagnosis"] in ("SCHZ", "CONTROL")):
        st = contrast("SCHZ", sub)
        ref = t1["group"]["SCHZ"]["adj_scanner"]["stats"]
        dd = max(abs(st[k][n]["d"] - ref[f"{n}.fa.{k}"]["d"]) for k, _ in METH for n in ROIS)
        dp = max(abs(st[k][n]["p_perm"] - ref[f"{n}.fa.{k}"]["p_perm"]) for k, _ in METH for n in ROIS)
        summary["check_vs_tier1_SCHZ"] = {"n": len(sub), "max_abs_diff_d": dd, "max_abs_diff_p_perm": dp}
        print(f"check vs ext_cohort_tier1.json (SCHZ, n = {len(sub)}): max |dd| {dd:.2e}, max |dp| {dp:.2e}")

# ---------------------------------------------------------------- summary
summary["font_issues"] = FONT_ISSUES
print("font check:", "all text is", FONT, FS, "pt" if not FONT_ISSUES else FONT_ISSUES)
(OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
md = [f"# LA5c paper figures: numbers ({len(ids)} scored subjects, LobeINR run {RUN})", "",
      "Scored per group (target): " + ", ".join(f"{g} {n_grp[g]} ({target[g]})" for g in GROUPS) + ".",
      "By scanner: " + ", ".join(f"{k} {v_}" for k, v_ in n_cell.items() if v_) + ".", "",
      "## Fig A (fig_a_claims; fig_main a = false fixels): per-subject values; differences are LobeINR - baseline", "",
      "| panel | baseline | baseline mean | LobeINR mean | median diff [IQR] | LobeINR better (Wilcoxon p) |", "|---|---|---|---|---|---|"]
for key, title, hb, lob, bases in PANELS:
    r = summary["fig_a"][key]
    for _, lab, _ in bases:
        x = r[lab]
        md.append(f"| {title} ({'higher' if hb else 'lower'} is better) | {lab} | {x['baseline_mean']:.3f} | {r['lobeinr_mean']:.3f} | "
                  f"{x['diff_median']:+.4f} [{x['diff_q25_q75'][0]:+.4f}, {x['diff_q25_q75'][1]:+.4f}] | "
                  f"{x['lobeinr_better']}/{x['n']} ({x['wilcoxon_p']:.1e}) |")
ff = summary["fig_a"]["false"]
md += ["", "Caption text for fig_main (a): LobeINR had fewer false fixels per WM voxel than MSMT-CSD in "
       f"{ff['CSD']['lobeinr_better']}/{ff['CSD']['n']} subjects (Wilcoxon p = {ff['CSD']['wilcoxon_p']:.1e}) and than INR-MSMT-CSD in "
       f"{ff['INR']['lobeinr_better']}/{ff['INR']['n']} (p = {ff['INR']['wilcoxon_p']:.1e})."]
md += ["", "## Fig B (fig_b_groups; fig_main b): patient - CONTROL FA, adjusted d [95% CI] (permutation p); * = p < 0.05", "",
       summary["fig_b_model"] + ".", ""]
for pat in PATS:
    fb = summary["fig_b"][pat]
    md += [f"### {pat} vs CONTROL (n = {fb['n_pat']} of {target[pat]} vs {fb['n_con']}{', interim' if fb['interim'] else ''})", ""]
    if not fb["estimated"]:
        md += [f"Not shown (fewer than {A.min_n} scored).", ""]
        continue
    md += ["| ROI | " + " | ".join(lb for _, lb in METH) + " |", "|---|" + "---|" * len(METH)]
    for n in ROIS:
        cells = []
        for k, _ in METH:
            x = fb["rows"][n][k]
            c = f"{x['d']:+.2f} [{x['d_ci95'][0]:+.2f}, {x['d_ci95'][1]:+.2f}] ({x['p_perm']:.3f}){'*' if x['p_perm'] < 0.05 else ''}"
            c += f", q {x['q_perm']:.3f}" if k == "ref" else f", ratio {x['beta_ratio_to_ref']:.2f}"
            cells.append(c)
        md.append(f"| {ROI_LAB[n]} | " + " | ".join(cells) + " |")
    md.append("")
if "check_vs_tier1_SCHZ" in summary:
    c = summary["check_vs_tier1_SCHZ"]
    md += [f"Check: on the tier-1 subjects (n = {c['n']}) the SCHZ model reproduces ext/ext_cohort_tier1.json "
           f"(max |diff| d {c['max_abs_diff_d']:.1e}, p_perm {c['max_abs_diff_p_perm']:.1e})."]
(OUT / "summary.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
