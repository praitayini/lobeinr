"""Shared figure style for the MIDL paper (modelled on the p2s note's Figs 1-3): muted blue-grey/teal palette, one accent
for "ours", red only for errors, light-grey rounded panels with a lowercase bold letter + short title + one grey subtitle,
one sans-serif family, hairline grey arrows. Figures are drawn at 6.3 in and printed at 6.0 in (MIDL text width), so
FS_LABEL >= 6.4 pt here prints at >= 6.1 pt. TikZ figures use style_tikz.tex with the same colours.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

SLATE = "#4a6274"        # structure, text emphasis
TEAL = "#3f8f9c"         # secondary family colour
TEAL_FILL = "#e6f0f2"    # pale teal fills
PANEL = "#f3f5f7"        # light panel grey
NAVY = "#1f3a5f"         # emphasis / measured data
ACCENT = "#2a7f62"       # "ours" / target (one accent)
ACCENT_FILL = "#e3f1ea"
ERROR = "#d55e00"        # vermilion: false fixels only
MISSED = "#8fb8d8"       # missed (pale blue)
GREY = "#6b7780"         # labels
HAIR = "#8a959e"         # arrows, hairlines
# method colours (paper), desaturated toward slate for side-by-side comparisons
METHOD = {"reference": "#333333", "msmt_csd": "#e39a8f", "nesh": "#f2b88a", "nodf": "#e8b7c8", "shorepred": "#b99bc4",
          "inr_msmtcsd": "#a9cbe8", "tw40": "#5f9bd3", "r2b": "#23518f"}
# paper palette: soft red family = baselines, blue family = neural fields, LobeINR darkest. Box fills use METHOD; thin lines,
# small dots and text use LINE (darker variants of the two pale colours). Vermilion (ERROR) is reserved for false fixels.
LINE = dict(METHOD, nodf="#c98aa2", inr_msmtcsd="#8bb9e3")   # INR line kept lighter than the no-lobe blue (#5f9bd3)
# header / label text: same hues darkened to >= 4.5:1 contrast on white (WCAG AA); marks keep METHOD / LINE
HEAD = dict(LINE, msmt_csd="#b95546", nesh="#aa6025", nodf="#a65c78", shorepred="#9161a2", inr_msmtcsd="#3c79b0",
            tw40="#35638e")
for _d in (METHOD, LINE, HEAD):   # phase 2: a2 = LobeINR, a2ll = - lobe layer; fixed = LobeINR (fixed) teal
    _d.setdefault("a2", _d["r2b"]); _d.setdefault("a2ll", _d["tw40"]); _d.setdefault("fixed", "#2f8a8a"); _d.setdefault("fixedll", "#93c9c4")
MARKER = {m: "o" for m in METHOD}      # colour only, no marker shapes
EDGE = {}
HOLLOW = set()


def darker(c, f=0.72):
    """Same hue, darker (box edges, median lines)."""
    import matplotlib.colors as mc
    r, g, b = mc.to_rgb(c)
    return (r * f, g * f, b * f)
FONT = "Nimbus Sans"     # Helvetica metric clone (URW base35 fonts)
FS_TITLE, FS_LABEL, FS_SMALL = 8.5, 6.8, 6.4

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": [FONT, "Liberation Sans", "DejaVu Sans"],
                     "mathtext.fontset": "cm", "font.size": FS_LABEL, "pdf.fonttype": 42, "savefig.dpi": 400,
                     "axes.edgecolor": HAIR, "axes.labelcolor": GREY, "xtick.color": GREY, "ytick.color": GREY})


class Canvas:
    """Figure in inches with helpers for panels, headers, labels and hairline arrows."""

    def __init__(self, w: float, h: float):
        self.W, self.H = w, h
        self.fig = plt.figure(figsize=(w, h))

    def fx(self, v): return v / self.W  # noqa: E704
    def fy(self, v): return v / self.H  # noqa: E704

    def text(self, x, y, s, size=FS_LABEL, color=GREY, **k):
        return self.fig.text(self.fx(x), self.fy(y), s, fontsize=size, color=color, **k)

    def panel(self, x, y, w, h, fc=PANEL, r=0.06):
        self.fig.add_artist(FancyBboxPatch((self.fx(x), self.fy(y)), self.fx(w), self.fy(h),
                                           boxstyle=f"round,pad=0,rounding_size={r / self.W}", transform=self.fig.transFigure,
                                           fc=fc, ec="none", zorder=-10))

    def header(self, x, y, letter, title, subtitle=None, color=NAVY):
        self.text(x, y, letter, size=FS_TITLE + 0.5, color=color, weight="bold", va="baseline")
        self.text(x + 0.16, y, title, size=FS_TITLE, color=color, weight="bold", va="baseline")
        if subtitle:
            self.text(x + 0.16, y - 0.14, subtitle, size=FS_SMALL, color=GREY, va="baseline")

    def arrow(self, p0, p1, color=HAIR, lw=0.8, ls="-", label=None, lcolor=None, rad=0.0):
        self.fig.add_artist(FancyArrowPatch((self.fx(p0[0]), self.fy(p0[1])), (self.fx(p1[0]), self.fy(p1[1])),
                                            transform=self.fig.transFigure, arrowstyle="-|>,head_length=0.32,head_width=0.16",
                                            mutation_scale=10, color=color, lw=lw, ls=ls,
                                            connectionstyle=f"arc3,rad={rad}"))
        if label:
            self.text((p0[0] + p1[0]) / 2, max(p0[1], p1[1]) + 0.05, label, color=lcolor or color, ha="center", va="bottom",
                      weight="bold")

    def save(self, path_noext):
        for ext in ("png", "pdf"):
            self.fig.savefig(f"{path_noext}.{ext}", dpi=400)
