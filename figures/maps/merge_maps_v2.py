#!/usr/bin/env python3
"""Stack the v2 appendix maps figure with PyMuPDF, as tools/merge_maps.py does for the paper's copy, with the top crop
taken from the top page's own height (merge_maps.py hard-codes it for the 5-row top): top crop y 7.0 to 0.334 pt above
its lower edge at y 0; bottom crop from y 6.0 to 6.869 pt above its lower edge, 3 pt below the top block. With the
5-row top (248.83 pt) this reproduces merge_maps.py exactly. A top page wider than TOPW (default: the paper's 430.557 pt)
loses the excess from its left white margin, so the page width and the top panels' positions stay the paper's.
Also writes a 150-dpi PNG next to OUT.pdf.
Usage: merge_maps_v2.py TOP.pdf BOTTOM.pdf OUT.pdf
"""
import os
import sys

import fitz  # PyMuPDF

top, bottom, out = sys.argv[1:4]
t, b = fitz.open(top), fitz.open(bottom)
tw, th, bw, bh = t[0].rect.width, t[0].rect.height, b[0].rect.width, b[0].rect.height
ty0, ty1 = 7.0, th - 0.334
tx0 = max(tw - float(os.environ.get("TOPW", 430.5570957742)), 0.0)
y0, by0, by1 = (ty1 - ty0) + 3.0, 6.0, bh - 6.869
W, H = max(tw - tx0, bw), y0 + (by1 - by0)
doc = fitz.open()
page = doc.new_page(width=W, height=H)
page.show_pdf_page(fitz.Rect(0, 0, tw - tx0, ty1 - ty0), t, 0, clip=fitz.Rect(tx0, ty0, tw, ty1))
page.show_pdf_page(fitz.Rect(0, y0, bw, H), b, 0, clip=fitz.Rect(0, by0, bw, by1))
doc.save(out, garbage=3, deflate=True)
fitz.open(out)[0].get_pixmap(dpi=150).save(out[:-4] + ".png")
print(f"page {W:.3f} x {H:.3f} pt")
