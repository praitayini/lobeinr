"""Render figure1.svg to PNG (review) and PDF (paper) with headless Chromium."""
import sys
from pathlib import Path
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent; OUT = Path(sys.argv[1]); names_arg = sys.argv[2:]
import base64
FD = HERE / "fonts"            # TeX Gyre Heros (Helvetica clone, as in figure2/3) + Latin Modern italic (Computer Modern math look)
_FACES = [("TeX Gyre Heros", "texgyreheros-regular.otf", 400, "normal"), ("TeX Gyre Heros", "texgyreheros-bold.otf", 700, "normal"),
          ("TeX Gyre Heros", "texgyreheros-italic.otf", 400, "italic"), ("LM Roman 10", "lmroman10-italic.otf", 400, "italic"),
          ("LM Roman 10", "lmroman10-regular.otf", 400, "normal")]
FONTS = "<style>" + "".join(
    f'@font-face{{font-family:"{fam}";src:url(data:font/otf;base64,{base64.b64encode((FD / f).read_bytes()).decode()}) format("opentype");'
    f'font-weight:{w};font-style:{st};}}' for fam, f, w, st in _FACES) + "</style>"
names = names_arg
with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome")
    for n in names:
        svg = (HERE / f"{n}.svg").read_text()
        w = int(svg.split('width="')[1].split('"')[0]); h = int(svg.split('height="')[1].split('"')[0])
        pg = b.new_page(viewport={"width": w, "height": h}, device_scale_factor=2)
        pg.set_content(f"<html><head>{FONTS}<style>html,body{{margin:0}}svg{{display:block}}</style></head><body>{svg}</body></html>")
        pg.wait_for_load_state("networkidle"); pg.evaluate("document.fonts.ready")
        pg.screenshot(path=str(OUT / f"{n}.png"), full_page=True)
        pg.pdf(path=str(OUT / f"{n}.pdf"), width=f"{w}px", height=f"{h}px", print_background=True,
               margin={"top": "0", "bottom": "0", "left": "0", "right": "0"})
        pg.close()
    b.close()
print("rendered", names)
