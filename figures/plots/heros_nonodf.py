"""Shared setup for the no-NODF appendix figures: TeX Gyre Heros from plots/fonts, output to $FIG_OUT."""
import os
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm

import common

HERE = Path(__file__).resolve().parent
for _f in ("texgyreheros-regular.otf", "texgyreheros-bold.otf"):   # loaded from plots/fonts only, not installed
    _fm.fontManager.addfont(str(HERE / "fonts" / _f))
FONT = "TeX Gyre Heros"
RC = {"font.family": "sans-serif", "font.sans-serif": [FONT, "Nimbus Sans", "DejaVu Sans"], "pdf.fonttype": 42, "ps.fonttype": 42,
      "mathtext.fontset": "custom", "mathtext.rm": FONT, "mathtext.it": f"{FONT}:italic", "mathtext.bf": f"{FONT}:bold",
      "mathtext.sf": FONT, "text.hinting": "no_hinting"}
plt.rcParams.update(RC)
common.OUT = Path(os.environ["FIG_OUT"])   # common.save writes to common.OUT
