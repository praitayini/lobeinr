"""Figure 1, multi-shell version (problem + idea through the lens of the 3-shell input). Copy of build_figures.py;
figure1.svg is untouched. q-space is drawn as nested translucent shells (radius ~ sqrt(b), i.e. q), b0 at the centre,
shell colour light -> dark for b = 1000 / 2000 / 3000 throughout. Nested-shell renders: assets/ms_render_ms_shells.py,
directions/counts/responses: assets/ms_meta.json.
Style: white page, Helvetica, pastel blocks, path-coloured arrows, gray loss spheres,
bold block names with gray notes, gray inset panel with zoom lines. Canvas 1100 px wide; fonts sized for \\linewidth = 433.6 pt (x0.394): notes >= 6.5 pt, labels 7.3 pt, titles 9 pt.
Writes figure1_mock.svg (render with: python3 render.py figure1_mock);
`python3 build_figures_ms_mock.py A` / `D` / `E` / `F` write figure1_mock{A,D,E,F}.svg. MOCKUP: panel b shows the per-shell learned noise
levels (Gaussian likelihood) in a rose accent used for nothing else."""
import base64, json, sys
from pathlib import Path
from PIL import Image

HERE = Path(__file__).resolve().parent
T = HERE / "trim"

# ---------------- palette (from the reference figure) ----------------
INK, GRAY, LGRAY = "#2b2b2b", "#6b6b6b", "#9a9a9a"
BLUE_F, BLUE_S, BLUE_A = "#cfe5ee", "#6f9fb0", "#2f7487"        # student path -> main network path
ORNG_F, ORNG_S, ORNG_A = "#f6d2b1", "#cf8f55", "#c8762f"        # teacher path -> fixed physics (no gradients)
GRN_F, GRN_S = "#d4ead4", "#7fb486"                              # residual block -> fODF output
LAV_F, LAV_S, LAV_A = "#ddd4ee", "#9a88c4", "#7461a8"            # transformer layer -> lobe layer
YEL_F, YEL_S = "#f6e4a8", "#cfae55"                              # linear embedding -> Fourier features
TEAL_F, TEAL_S = "#4f8fa3", "#2f6676"                            # patch merging -> output head
GRN_D = "#3f7f4a"
CARD_A_ARR, CARD_B_ARR = "#b08a2e", "#3f8a6e"                     # arrow colours of the yellow (sparse) and mint (dense) cards
PBLUE = "#2f6db5"                                                # "predict the unmeasured directions"
VERM, MISS = "#d9622b", "#5aa9d6"
INSET_F, INSET_S = "#f6f6f6", "#cfcfcf"
VAR = sys.argv[1] if len(sys.argv) > 1 else ""                 # "" = first mock, "A" / "D" / "E" / "F" = variants
DD = 50 if VAR == "D" else 0                                     # variant D: extra height for the top training loop
ROSE = "#a3436f"                                                 # learned per-shell noise levels sigma_b (likelihood weights)


def mix(c, w, t):
    a = [int(c[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(w[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(a, b))


SIZES = {p.stem: Image.open(p).size for p in T.glob("*.png")}


def b64(name):
    p = HERE / "trim_print" / f"{name}.png"   # print-resolution copy when present
    p = p if p.exists() else T / f"{name}.png"
    return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode()


def imgc(name, cx, cy, w=None, h=None):
    W, H = SIZES[name]
    if w is None:
        w = h * W / H
    if h is None:
        h = w * H / W
    return f'<image href="{b64(name)}" x="{cx - w / 2:.1f}" y="{cy - h / 2:.1f}" width="{w:.1f}" height="{h:.1f}"/>'


def t(x, y, s, cls="n", anchor="middle", extra=""):
    return f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" text-anchor="{anchor}" {extra}>{s}</text>'


def label(x, y, bold, note=None, note2=None, anchor="middle"):
    out = t(x, y, bold, "b", anchor)
    if note:
        out += t(x, y + 21, note, "g", anchor)
    if note2:
        out += t(x, y + 40, note2, "g", anchor)
    return out


def mk(c):
    return f"url(#m{c.strip('#')})"


ARROW, ARROW_W = LAV_A, 1.8                                       # one arrow style for the whole figure: purple, 1.8 px


def line(x1, y1, x2, y2, c=GRAY, w=1.3, dash=None, head=True, color=None):
    if head:
        c, w = color or ARROW, ARROW_W
    d = f' stroke-dasharray="{dash}"' if dash else ""
    m = f' marker-end="{mk(c)}"' if head else ""
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{c}" stroke-width="{w}" stroke-linecap="round"{d}{m}/>'


def path(d, c=GRAY, w=1.3, dash=None, head=True, color=None):
    if head:
        c, w = color or ARROW, ARROW_W
    ds = f' stroke-dasharray="{dash}"' if dash else ""
    m = f' marker-end="{mk(c)}"' if head else ""
    return f'<path d="{d}" fill="none" stroke="{c}" stroke-width="{w}" stroke-linecap="round" stroke-linejoin="round"{ds}{m}/>'


def slab(x, y, w, h, d, f, s, op=1):
    top, side = mix(f, "#ffffff", .35), mix(f, "#000000", .10)
    return (f'<g stroke="{s}" stroke-width=".9" stroke-linejoin="round" opacity="{op}">'
            f'<polygon points="{x},{y} {x + d},{y - d} {x + w + d},{y - d} {x + w},{y}" fill="{top}"/>'
            f'<polygon points="{x + w},{y} {x + w + d},{y - d} {x + w + d},{y + h - d} {x + w},{y + h}" fill="{side}"/>'
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{f}"/></g>')


def cube(x, y, a, f, s, grid=0):
    """Cube with front face a x a at (x, y), depth a/2; optional grid lines on the front face."""
    d = a * .45
    g = slab(x, y, a, a, d, f, s)
    for i in range(1, grid):
        g += (f'<line x1="{x + i * a / grid}" y1="{y}" x2="{x + i * a / grid}" y2="{y + a}" stroke="{s}" stroke-width=".6"/>'
              f'<line x1="{x}" y1="{y + i * a / grid}" x2="{x + a}" y2="{y + i * a / grid}" stroke="{s}" stroke-width=".6"/>')
    return g


def loss(x, y, r=15):
    return (f'<circle cx="{x}" cy="{y}" r="{r}" fill="url(#ls)" stroke="#555" stroke-width=".8"/>'
            f'<text x="{x}" y="{y + 6}" class="mi" text-anchor="middle" style="font-size:18px">ℒ</text>')


def legend(x, y, items, step=None):
    out = []
    for f, s, l in items:
        st = f' stroke="{s}" stroke-width="1.6" stroke-dasharray="3 2"' if f == "#ffffff" else ""
        out.append(f'<rect x="{x}" y="{y - 13}" width="15" height="15" rx="4.5" fill="{f}"{st}/>'
                   + t(x + 22, y, l, "g", "start", 'style="font-size:16.5px;fill:#444"'))
        x += step or (36 + 6.1 * len(l))
    return "".join(out)


STYLE = f"""
text {{ font-family: "TeX Gyre Heros", "Helvetica Neue", Helvetica, Arial, sans-serif; fill: {INK}; }}
.ttl {{ font-size: 23px; font-weight: 700; }}
.pl {{ font-size: 23px; font-weight: 700; }}
.b {{ font-size: 18.5px; font-weight: 700; fill: #333; }}
.pill {{ font-size: 15.5px; font-weight: 700; }}
.g {{ font-size: 16.5px; fill: {GRAY}; }}
.n {{ font-size: 17px; fill: #444; }}
.s {{ font-size: 16.5px; fill: {GRAY}; }}
.mi {{ font-family: "LM Roman 10", "Latin Modern Roman", serif; font-style: italic; fill: #222; }}
.pi {{ font-size: 16.5px; fill: #444; font-variant-numeric: tabular-nums; }}
"""


def svg(W, H, body, cols, ident):
    m = "".join(f'<marker id="m{c.strip("#")}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.5" markerHeight="6.5" '
                f'orient="auto-start-reverse"><path d="M1.5,1.8 L9,5 L1.5,8.2 z" fill="{c}" stroke="{c}" stroke-width="1.4" stroke-linejoin="round"/></marker>' for c in cols)
    return (f'<svg id="{ident}" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">'
            f'<defs><style>{STYLE}</style>{m}'
            f'<radialGradient id="ls" cx=".35" cy=".3" r=".8"><stop offset="0" stop-color="#f4f4f4"/>'
            f'<stop offset=".55" stop-color="#bdbdbd"/><stop offset="1" stop-color="#7d7d7d"/></radialGradient></defs>'
            f'<rect width="{W}" height="{H}" fill="#fff"/>{body}</svg>')


def card(x, y, w, h, f):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="18" fill="{f}"/>'


def pill(cx, cy, s, c, f="#ffffff", pad=11):
    w = 7.9 * len(s) + 2 * pad
    return (f'<rect x="{cx - w / 2:.1f}" y="{cy - 12}" width="{w:.1f}" height="24" rx="12" fill="{f}" stroke="{c}" stroke-width="1.2"/>'
            + t(cx, cy + 5, s, "pill", extra=f'style="fill:{c}"'))


def gap_mid(a, ax, ah, b, bx, bh):
    """x midway between the right edge of image a and the left edge of image b (both placed by centre and height)."""
    return ((ax + ah * SIZES[a][0] / SIZES[a][1] / 2) + (bx - bh * SIZES[b][0] / SIZES[b][1] / 2)) / 2


def card(x, y, w, h, f):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="18" fill="{f}"/>'


def pill(cx, cy, s, c, f="#ffffff", pad=11):
    w = 7.9 * len(s) + 2 * pad
    return (f'<rect x="{cx - w / 2:.1f}" y="{cy - 12}" width="{w:.1f}" height="24" rx="12" fill="{f}" stroke="{c}" stroke-width="1.2"/>'
            + t(cx, cy + 5, s, "pill", extra=f'style="fill:{c}"'))


def gap_mid(a, ax, ah, b, bx, bh):
    """x midway between the right edge of image a and the left edge of image b (both placed by centre and height)."""
    return ((ax + ah * SIZES[a][0] / SIZES[a][1] / 2) + (bx - bh * SIZES[b][0] / SIZES[b][1] / 2)) / 2


def title(x, y, letter, s):
    return t(x, y, letter, "pl", "start") + t(x + 31, y, s, "ttl", "start")



MS = json.load(open(HERE / "assets" / "ms_meta.json"))
SH = (1000, 2000, 3000)
SHC = {b: "#" + "".join(f"{round(255 * x):02x}" for x in MS["shell_rgb"][str(b)]) for b in SH}      # measured, light -> dark
PRC = {b: "#" + "".join(f"{round(255 * x):02x}" for x in MS["pred_rgb"][str(b)]) for b in SH}       # predicted, light -> dark
B0C = "#4d4d4d"



# ---------- vector nested-shell icons, same drawing as the \shellicon macros of figure2_ms.tex ----------
import math
_E, _A = math.radians(25), math.radians(35)                      # view of assets/ms2_train_dirs.json (elev 25, azim 35)
_C = (math.cos(_E) * math.cos(_A), math.cos(_E) * math.sin(_A), math.sin(_E))
_RT = (-math.sin(_A), math.cos(_A), 0.0)
_UP = (-math.sin(_E) * math.cos(_A), -math.sin(_E) * math.sin(_A), math.cos(_E))
_RA = Path(HERE / "assets" / "runA_sp6")


def _proj(g):
    n = math.sqrt(sum(c * c for c in g)) or 1
    g = [c / n for c in g]
    d = sum(a * b for a, b in zip(g, _C))
    if d < 0:                                                      # antipodal flip to the front hemisphere
        g, d = [-c for c in g], -d
    return sum(a * b for a, b in zip(g, _RT)), sum(a * b for a, b in zip(g, _UP)), d


def _shell_of(b):
    return min(SH, key=lambda s: abs(s - b))


def _table(prefix):
    bv = [float(v) for v in (_RA / f"{prefix}.bval").read_text().split()]
    rows = [[float(v) for v in l.split()] for l in (_RA / f"{prefix}.bvec").read_text().strip().splitlines()]
    return bv, list(zip(*rows))


def _idx(name):
    return [int(v) for v in (_RA / name).read_text().replace(",", " ").split()]


def run_a_dirs():
    """(train, predicted) lists of (bval, g) for run A, sp6 split: train = the 6 fitted per shell, predicted = every other DWI."""
    bv, g = _table("dwi")
    inp, tr = _idx("input_indices.txt"), set(_idx("train_indices.txt"))
    train = [(b, v) for i, b, v in zip(inp, bv, g) if b > 100 and i in tr]
    pred = [(b, v) for i, b, v in zip(inp, bv, g) if b > 100 and i not in tr]
    tb, tg = _table("test_dwi")
    pred += [(b, v) for b, v in zip(tb, tg) if b > 100]
    return train, pred


def ref_dirs():
    return [(b, v) for b in SH for v in MS["reference"][str(b)]["bvec"]]


def shellicon(cx, cy, R, groups, uid):
    """Nested translucent ball-shaded shells (radius ~ sqrt(b)), sticks from the centre, white-ringed dots, b0 at the centre.
    groups: list of (dirs [(bval, g)], colour per shell dict, dot radius px, sticks?)."""
    out = ["<defs>"]
    for b in SH:
        c22 = mix(SHC[b], "#ffffff", .78)
        out.append(f'<radialGradient id="bs{uid}{b}" cx=".38" cy=".32" r=".75"><stop offset="0" stop-color="#ffffff"/>'
                   f'<stop offset=".55" stop-color="{c22}"/><stop offset="1" stop-color="{mix(c22, "#000000", .38)}"/></radialGradient>')
    out.append("</defs>")
    for b in SH[::-1]:
        r = R * math.sqrt(b / 3000)
        out.append(f'<circle cx="{cx}" cy="{cy}" r="{r:.1f}" fill="url(#bs{uid}{b})" opacity=".6"/>'
                   f'<circle cx="{cx}" cy="{cy}" r="{r:.1f}" fill="none" stroke="{mix(SHC[b], "#ffffff", .25)}" stroke-width=".9"/>')
    dots_ = []
    for dirs, cols, rad, stick in groups:
        for b, g in dirs:
            sb = _shell_of(b)
            x, y, d = _proj(g)
            r = R * math.sqrt(sb / 3000)
            px, py_ = cx + r * x, cy - r * y
            if stick:
                out.append(f'<line x1="{cx}" y1="{cy}" x2="{px:.1f}" y2="{py_:.1f}" stroke="{SHC[sb]}" stroke-width="1" opacity=".5"/>')
            dots_.append((d, px, py_, cols[sb], rad))
    for d, px, py_, c, rad in sorted(dots_):
        out.append(f'<circle cx="{px:.1f}" cy="{py_:.1f}" r="{rad}" fill="{c}" stroke="#ffffff" stroke-width="{max(.6, rad * .22):.2f}"/>')
    out.append(f'<circle cx="{cx}" cy="{cy}" r="3.6" fill="{INK}" stroke="#ffffff" stroke-width=".8"/>')
    return "".join(out)


def shell_r(name, h):
    """Outer (b = 3000) shell radius in SVG px for a nested-shell render drawn at height h (square, centred)."""
    return h * MS["crop"][name]["outer_shell_radius_frac_of_width"]


def dots(x, y, cols, r=5.5, step=13.5):
    return "".join(f'<circle cx="{x + i * step:.1f}" cy="{y:.1f}" r="{r}" fill="{c}"/>' for i, c in enumerate(cols))


def kernel(cx, cy, coefs, R, col):
    """Axially symmetric WM response at one shell, sum_l R_l(b) Y_l0(theta), as a polar outline (fiber axis vertical),
    normalised to its own maximum. MRtrix zonal coefficients: amplitude = sum_l c_l sqrt((2l+1)/4pi) P_l(cos theta)."""
    import numpy as np
    from numpy.polynomial import legendre
    th = np.linspace(0, 2 * np.pi, 181)
    a = np.zeros_like(th)
    for k, c in enumerate(coefs):
        l = 2 * k
        P = legendre.legval(np.cos(th), [0] * l + [1])
        a += c * np.sqrt((2 * l + 1) / (4 * np.pi)) * P
    a = np.clip(a, 0, None) / a.max()
    pts = " ".join(f"{cx + R * r * np.sin(t):.1f},{cy - R * r * np.cos(t):.1f}" for t, r in zip(th, a))
    return (f'<line x1="{cx}" y1="{cy - R - 3}" x2="{cx}" y2="{cy + R + 3}" stroke="#c8c8c8" stroke-width=".8" stroke-dasharray="2 2"/>'
            f'<polygon points="{pts}" fill="{mix(col, "#ffffff", .55)}" stroke="{col}" stroke-width="1.1"/>')


def isoplot(x, y, w, h):
    """Isotropic responses (GM, CSF) of the reference fit vs b, each divided by its b = 0 value; dots in shell colours."""
    bs = MS["response"]["shells_b"]
    out = [f'<line x1="{x}" y1="{y + h}" x2="{x + w + 4}" y2="{y + h}" stroke="#9a9a9a" stroke-width=".8"/>',
           f'<line x1="{x}" y1="{y + h}" x2="{x}" y2="{y - 4}" stroke="#9a9a9a" stroke-width=".8"/>']
    for n, dash in (("gm", None), ("csf", "3 2")):
        v = [r[0] for r in MS["response"][n]]
        v = [q / v[0] for q in v]
        P = [(x + w * b / 3000, y + h * (1 - q)) for b, q in zip(bs, v)]
        d = f' stroke-dasharray="{dash}"' if dash else ""
        out.append(f'<polyline points="{" ".join(f"{a:.1f},{c:.1f}" for a, c in P)}" fill="none" stroke="#777" stroke-width="1.1"{d}/>')
        for (a, c), b in zip(P[1:], SH):
            out.append(f'<circle cx="{a:.1f}" cy="{c:.1f}" r="3.2" fill="{SHC[b]}"/>')
        out.append(f'<circle cx="{P[0][0]:.1f}" cy="{P[0][1]:.1f}" r="3.2" fill="{B0C}"/>')
        out.append(t(P[-1][0] + (1 if n == "gm" else 7), P[-1][1] + (-8 if n == "gm" else 5), n.upper(), "s", "middle" if n == "gm" else "start", 'style="font-size:16px"'))
    out.append(t(x + w / 2, y + h + 16, "b", "mi", extra='style="font-size:16px"'))
    return "".join(out)


# ============================== FIGURE 1 (multi-shell) ==============================
def fig1(PI):
    W, H = 1100, 890
    DY = 18                                                       # panel a cards lost a note line: pull panel b up by DY
    s = [card(6, 46, 494, 306 - DY, "#fcf5dc"), card(516, 46, 578, 306 - DY, "#eaf4f1"),
         title(16, 34, "a", "MSMT-CSD invents and misses fibers on six directions")]
    cy = 185
    ly0 = cy + 107                                               # baseline of the bold labels under panel a
    hs = 160                                                     # nested-shell render height
    # measured -> MSMT-CSD -> bad fit
    sx, fx0 = 118, 378
    TRAIN, PRED = run_a_dirs()
    r = 0.4672 * hs                                               # msx renders: outer shell = 0.467 of the image width
    s.append(imgc("msx_meas", sx, cy, h=hs))
    ca = ((sx + r) + (fx0 - 75 * SIZES["c1_a_msmt"][0] / SIZES["c1_a_msmt"][1])) / 2
    s.append(line(ca - 30, cy, ca + 30, cy, color=CARD_A_ARR))
    s.append(t(ca, cy - 10, "MSMT-CSD", "n"))
    s.append(imgc("c1_a_msmt", fx0, cy, h=150))
    s.append(label(sx, ly0, "Sparse sampling", "6 directions × 3 shells + b0"))
    s.append(label(fx0, ly0, "fODF from 6 / shell"))
    s.append(legend(fx0 - 136, ly0 + 24, [(VERM, mix(VERM, "#000000", .2), "invented fiber"), ("#ffffff", "#222222", "missed fiber")], 128))
    # wanted -> MSMT-CSD -> reference
    wx, rx = 678, 932                                             # centred in the mint card, same spacing as the yellow one
    r2 = 0.4672 * hs
    s.append(imgc("msx_dense", wx, cy, h=hs))
    cb = ((wx + r2) + (rx - 85 * SIZES["c1_a_ref"][0] / SIZES["c1_a_ref"][1])) / 2
    s.append(line(cb - 30, cy, cb + 30, cy, color=CARD_B_ARR))
    s.append(t(cb, cy - 10, "MSMT-CSD", "n"))
    s.append(imgc("c1_a_ref", rx, cy, h=170))
    nref = [MS["reference"][str(b)]["n"] for b in SH]
    s.append(label(wx, ly0, "Dense sampling", f"{' / '.join(map(str, nref))} per shell"))
    s.append(label(rx, ly0, "Reference fODF", "two fibers, one weak"))
    # the task: an elbow connector from the top of the sparse shells to the top of the dense shells
    ye, rr = 72, 12
    s.append(path(f"M {sx} {cy - r - 16} V {ye + rr} Q {sx} {ye} {sx + rr} {ye} H {wx - rr} Q {wx} {ye} {wx} {ye + rr} V {cy - r2 - 18}", color=PBLUE))
    s.append(t(340, ye - 8, "predict the unmeasured directions", "g", extra=f'style="fill:{PBLUE};font-weight:700"'))
    # shell key (shared by every nested-shell render)
    # shell key: a small two-line legend in the top-right corner of the mint card
    KS = 'style="font-size:14px"'
    kr, ky, cw = 1080, 70, 7.8                                     # right edge, first baseline, digit width at 14 px
    items = [(SHC[1000], "1000", 4.2), (SHC[2000], "2000", 4.2), (SHC[3000], "3000", 4.2), (B0C, "0", 3.4)]
    widths = [12 + cw * len(lab) for _, lab, _ in items]           # dot + gap + label
    x = kr - (sum(widths) + 12 * (len(items) - 1))
    s.append(t(x - 6, ky, "b =", "g", "end", KS))
    for (c, lab, rr_), w in zip(items, widths):
        s.append(f'<circle cx="{x + 4:.1f}" cy="{ky - 5}" r="{rr_}" fill="{c}"/>' + t(x + 12, ky, lab, "g", "start", KS))
        x += w + 12
    s.append(t(kr, ky + 18, "q-space shells: radius grows with √b, b = 0 at the center", "g", "end", KS))

    # ---------- (b) idea ----------
    ib = len(s)                                                   # panel b starts here; drawn in layout coords, shifted up by DY
    s.append(card(6, 392, 1088, H - 398 + DD, "#f4f2fb"))
    y0 = 378
    s.append(title(16, y0, "b", "One fODF field per subject; learned shell weighting; lobes inside the loss"))
    ic = len(s)                                                   # variant D: content below the title shifts down by DD
    cy = 610
    dx = 88
    s.append(imgc("scan_b2000", dx, cy, h=112))
    s.append(f'<rect x="{dx - 4}" y="{cy - 12}" width="7" height="7" fill="none" stroke="{GRN_D}" stroke-width="1.5"/>')
    s.append(label(dx, cy + 82, "Sparse scan", "6 directions", "× 3 shells + b0"))
    s.append(line(dx + 48, cy, 162, cy, BLUE_A, 1.8))
    # field
    gw = 200
    gh = gw * SIZES["grid"][1] / SIZES["grid"][0]
    gx, gy = 172, cy - gh / 2
    s.append(f'<rect x="{gx - 6}" y="{gy - 8}" width="{gw + 12}" height="{gh + 16}" rx="16" fill="#e3f1e3" stroke="{GRN_S}" stroke-width="1.4"/>')
    s.append(imgc("grid", gx + gw / 2, cy, w=gw))
    qx, qy = GRID_Q
    qx, qy = gx + qx * gw / SIZES["grid"][0], gy + qy * gw / SIZES["grid"][0]
    s.append(f'<line x1="{qx - 32}" y1="{qy - 34}" x2="{qx - 4}" y2="{qy - 4}" stroke="{GRN_D}" stroke-width="1.1"/>')
    s.append(t(qx - 38, qy - 42, "x", "mi", extra=f'style="font-size:28px;fill:{GRN_D}"'))
    s.append(label(gx + gw / 2, gy + gh + 34, "Continuous field f(x)", "one fODF per x, for every shell"))
    ex = gx + gw + 6                                             # right edge of the field box
    # branch 1: forward model (fixed physics) -> signal on all three shells
    BX, BW, BH = 440, 650, 214                                    # the two blocks: same x, width and height
    ub_top, lb_top = 396, 620
    lb_bot = lb_top + BH
    py, ly = ub_top + BH / 2, lb_top + 98                         # cy sits midway: the branches are mirror images
    bx, bw, by, bh = 462, 216, py - 76, 152
    s.append(f'<rect x="{BX}" y="{ub_top}" width="{BW}" height="{BH}" rx="14" fill="none" stroke="#c9c3dc" stroke-width="1"/>')
    s.append(f'<rect x="{BX}" y="{lb_top}" width="{BW}" height="{BH}" rx="14" fill="none" stroke="#c9c3dc" stroke-width="1"/>')
    jx, rc = ex + 44, 12                                           # x of the two branch risers; corner radius
    s.append(path(f"M {ex} {cy - 14} H {jx - rc} Q {jx} {cy - 14} {jx} {cy - 14 - rc} V {py + rc} Q {jx} {py} {jx + rc} {py} H {BX - 2}", BLUE_A, 1.8))
    if VAR not in ("E", "F"):
        s.append(t(bx + bw / 2, by + 16, "Forward model", "b"))   # centred above its content
        # WM kernels R_l(b): one per shell (left); isotropic decay e^{-bD} (right)
        wm = MS["response"]["wm"]
        kx0 = bx + 26
        s.append(t(kx0 + 30, by + 48, 'R<tspan dy="4" style="font-size:14px">l</tspan><tspan dy="-4" style="font-style:normal">(b)</tspan>',
                   "mi", extra='style="font-size:18px"'))
        for i, b in enumerate(SH):
            s.append(kernel(kx0 + 30 * i, by + 86, wm[i + 1], 14, SHC[b]))
        ix = bx + 120
        s.append(t(ix + 30, by + 48, "e", "mi", "end", 'style="font-size:18px"') + t(ix + 31, by + 40, "−bD", "mi", "start", 'style="font-size:15px"'))
        s.append(isoplot(ix, by + 62, 46, 40))
        s.append(t(bx + bw / 2, by + bh - 9, "fixed physics, shared f(x)", "s"))
        hp = 140
        rp = 0.4672 * hp
        pcx = 816
        a0, a1 = bx + bw + 6, pcx - rp - 15
        s.append(line(a0, py, a1, py, PBLUE, 1.8))
        s.append(t((a0 + a1) / 2, py - 10, "predict", "n", extra=f'style="fill:{PBLUE};font-weight:700"'))   # centred on its arrow
        s.append(imgc("msx_pred", pcx, py, h=hp))
        lx0 = pcx + rp + 10
        s.append(t(lx0, py - 32, "Signal on all", "b", "start") + t(lx0, py - 10, "three shells", "b", "start"))
        WT = {0: 0.7, 1000: 0.6, 2000: 1.5, 3000: 2.4}                  # learned 1/(2 sigma_b^2), normalised
        rad = {b: 5.5 * math.sqrt(WT[b] / 1.5) for b in SH}           # dot area ~ weight
        opa = {1000: .55, 2000: .8, 3000: 1}
        cxs, xx = {}, lx0 + 1
        for b in SH:
            cxs[b] = xx + rad[b]; xx += 2 * rad[b] + 3.5
        for yy, cols in ((py + 15, PRC), (py + 39, SHC)):
            s.append("".join(f'<circle cx="{cxs[b]:.1f}" cy="{yy:.1f}" r="{rad[b]:.1f}" fill="{cols[b]}" opacity="{opa[b]}"/>' for b in SH))
        s.append(t(xx + 4, py + 21, "predicted", "g", "start") + t(xx + 4, py + 45, "measured (6 / shell)", "g", "start"))
        if VAR == "A":
            s.append(t(xx + 4, py + 64, "dot size = weight", "g", "start", 'style="font-size:14px"'))
        if VAR:
            WB = (0, 1000, 2000, 3000)
            if VAR == "A":
                bx0, bb, bwid, pitch, hmax, fs = 1003, 440, 12, 21, 22, 13
                s.append(t(lx0, 420, "learned shell", "g", "start", f'style="font-size:14px;fill:{ROSE};font-weight:700"')
                         + t(lx0, 437, "weight 1/σ²", "g", "start", f'style="font-size:14px;fill:{ROSE};font-weight:700"'))
            else:
                bx0, bb, bwid, pitch, hmax, fs = 1010, 440, 10, 20, 16, 12
            s.append(f'<line x1="{bx0 - 4}" y1="{bb}" x2="{bx0 + 3 * pitch + bwid + 4}" y2="{bb}" stroke="#9a9a9a" stroke-width=".8"/>')
            for i, b in enumerate(WB):
                hh, xc = hmax * WT[b] / 2.4, bx0 + i * pitch + bwid / 2
                s.append(f'<rect x="{bx0 + i * pitch}" y="{bb - hh:.1f}" width="{bwid}" height="{hh:.1f}" fill="{B0C if b == 0 else SHC[b]}"/>')
                s.append(t(xc, bb - hh - 4, f"{WT[b]:.1f}", "g", extra=f'style="font-size:{fs}px"')
                         + t(xc, bb + fs, "b0" if b == 0 else f"{b // 1000}k", "g", extra=f'style="font-size:{fs}px"'))
        SUB = 'style="font-size:12px" dy="4"'
        if not VAR:
            s.append(t(lx0, py + 94, 'weight <tspan style="font-family:\'STIX Two Math\',\'Apple Symbols\',serif;font-weight:400">∝</tspan> 1/σ²',
                     "g", "start", f'style="fill:{ROSE};font-weight:700"'))
        # learned noise levels: a rose chip under the forward model, arrow into the weighted comparison
        if not VAR:
            chip = "".join(f'<tspan style="font-family:TeX Gyre Heros;font-style:italic">σ</tspan><tspan {SUB}>{b}</tspan><tspan dy="-4"> </tspan>'
                         for b in (0, 1000, 2000, 3000)) + "(learned)"
            ccx, ccy, cw_ = bx + bw / 2, ub_top + BH - 18, 228
            s.append(f'<rect x="{ccx - cw_ / 2:.1f}" y="{ccy - 12}" width="{cw_}" height="24" rx="12" fill="{mix(ROSE, "#ffffff", .9)}" stroke="{ROSE}" stroke-width="1.2"/>')
            s.append(t(ccx, ccy + 5, chip, "pill", extra=f'style="fill:{ROSE}"'))
            s.append(line(ccx + cw_ / 2 + 2, ccy, lx0 - 8, ccy, color=ROSE))
            # inset: learned weights per b-value group (bars in shell colours, b0 dark gray)
            bx0, bb, bwid, pitch, hmax = 990, 452, 14, 25, 26
            s.append(t(lx0, 420, "learned", "g", "start", f'style="font-size:14px;fill:{ROSE};font-weight:700"')
                     + t(lx0, 437, "weight per b", "g", "start", f'style="font-size:14px;fill:{ROSE};font-weight:700"'))
            s.append(f'<line x1="{bx0 - 4}" y1="{bb}" x2="{bx0 + 3 * pitch + bwid + 4}" y2="{bb}" stroke="#9a9a9a" stroke-width=".8"/>')
            for i, b in enumerate((0, 1000, 2000, 3000)):
                hh = hmax * WT[b] / 2.4
                c = B0C if b == 0 else SHC[b]
                s.append(f'<rect x="{bx0 + i * pitch}" y="{bb - hh:.1f}" width="{bwid}" height="{hh:.1f}" fill="{c}"/>')
                s.append(t(bx0 + i * pitch + bwid / 2, bb - hh - 4, f"{WT[b]:.1f}", "g", extra='style="font-size:13px"'))
    else:                                                         # variants E / F: small fixed forward model, learned shell noise in focus
        F = VAR == "F"                                            # F: block title, smaller weight inset, b-value axis, b0 = 10-subject mean
        WT = {0: 0.622, 1000: 0.711, 2000: 1.608, 3000: 2.747} if F else {0: 0.7, 1000: 0.6, 2000: 1.5, 3000: 2.4}   # phase 2: A2 learned w_g, mean of the 10 held-out subjects, epoch 40 (fig_ablation.json weights_mean)
        if F:
            s.append(t(BX + 16, ub_top + 24, "Shell weighting", "b", "start"))
        WB = (0, 1000, 2000, 3000)
        fx0, fx1, fy0, fy1 = 452, 590, 463, 545
        s.append(f'<rect x="{fx0}" y="{fy0}" width="{fx1 - fx0}" height="{fy1 - fy0}" rx="10" fill="#ffffff" fill-opacity=".55" stroke="{ORNG_S}" stroke-width="1.1"/>')
        fcx = (fx0 + fx1) / 2
        dj = lambda j: f'<tspan class="mi" style="font-size:15px">D</tspan><tspan style="font-size:10px" dy="3">{j}</tspan>'
        s.append(t(fcx, fy0 + 20, "fixed WM response,", "g", extra='style="font-size:14px"')
                 + t(fcx, fy0 + 37, f'learned {dj(1)}<tspan dy="-3">, </tspan>{dj(2)}', "g", extra='style="font-size:14px"'))
        wm = MS["response"]["wm"]
        for i, b in enumerate(SH):
            s.append(kernel(fcx + 24 * (i - 1), fy0 + 62, wm[i + 1], 9, SHC[b]))
        hp = 124 if F else 120
        sy = py + 9 if F else py                                  # F: sphere row sits lower, clear of the block title
        rp = 0.4672 * hp
        nx0, nx1, ny0, ny1 = (884, 1082, 438, 590) if F else (858, 1082, 408, 598)
        a0 = fx1 + 6
        a1 = (a0 + nx0 - 4 - 2 * rp - 20) / 2 if F else 664          # F: equal-length arrows either side of the sphere
        pcx = a1 + 12 + rp
        s.append(line(a0, sy, a1, sy, PBLUE, 1.8))
        s.append(t((a0 + a1) / 2, sy - 10, "predict", "n", extra=f'style="fill:{PBLUE};font-weight:700"'))
        s.append(imgc("msx_pred", pcx, sy, h=hp))
        s.append(t(pcx, sy - rp - 16, "Signal on all three shells", "b"))
        rad = {b: 5.5 * math.sqrt(WT[b] / 1.5) for b in SH}         # dot area ~ weight
        opa = {1000: .55, 2000: .8, 3000: 1}
        gx0 = fx0 + 6
        for yy, cols, lab in ((fy1 + 27, PRC, "predicted"), (fy1 + 51, SHC, "measured (6 / shell)")):
            xx = gx0
            for b in SH:
                s.append(f'<circle cx="{xx + rad[b]:.1f}" cy="{yy - 5:.1f}" r="{rad[b]:.1f}" fill="{cols[b]}" opacity="{opa[b]}"/>')
                xx += 2 * rad[b] + 3.5
            s.append(t(xx + 2, yy, lab, "g", "start"))
            if lab == "predicted":
                s.append(t(xx + 2 + 67.4 + 16, yy, "dot size = weight", "g", "start", 'style="font-size:14px"'))
        # learned shell noise: the novelty, a rose-framed block with a large bar chart
        ncx = (nx0 + nx1) / 2
        s.append(line(pcx + rp + 8, sy, nx0 - 4, sy))
        s.append(f'<rect x="{nx0}" y="{ny0}" width="{nx1 - nx0}" height="{ny1 - ny0}" rx="12" fill="#ffffff" fill-opacity=".55" stroke="{ROSE}" stroke-width="1.4"/>')
        if F:
            s.append(t(ncx, ny0 + 22, "Learned weight per shell", "b", extra=f'style="fill:{ROSE};font-size:15px"'))
            s.append(t(ncx, ny0 + 40, "one σ per b, weight 1/σ²", "g", extra='style="font-size:14px"'))
            bwid, pitch, hmax, bb, fs = 20, 40, 46, ny1 - 40, 13
        else:
            s.append(t(ncx, ny0 + 28, "Learned shell noise", "b", extra=f'style="fill:{ROSE}"'))
            s.append(t(ncx, ny0 + 50, "one σ per b, weight 1/σ²", "g"))
            bwid, pitch, hmax, bb, fs = 28, 46, 70, ny1 - 32, 15
        bx0 = ncx - (3 * pitch + bwid) / 2
        s.append(f'<line x1="{bx0 - 8:.1f}" y1="{bb}" x2="{bx0 + 3 * pitch + bwid + 8:.1f}" y2="{bb}" stroke="#9a9a9a" stroke-width=".8"/>')
        for i, b in enumerate(WB):
            hh, xc = hmax * WT[b] / max(WT.values()), bx0 + i * pitch + bwid / 2   # tallest bar keeps the old height
            s.append(f'<rect x="{bx0 + i * pitch:.1f}" y="{bb - hh:.1f}" width="{bwid}" height="{hh:.1f}" fill="{B0C if b == 0 else SHC[b]}"/>')
            s.append(t(xc, bb - hh - 5, f"{WT[b]:.2f}" if F else f"{WT[b]:.1f}", "g", extra=f'style="font-size:{fs}px"')
                     + t(xc, bb + fs + 2, str(b) if F else ("b0" if b == 0 else f"{b // 1000}k"), "g", extra=f'style="font-size:{fs}px"'))
        if F:
            s.append(t(ncx, bb + 31, '<tspan class="mi" style="font-size:14px">b</tspan> (s/mm²)', "g", extra='style="font-size:13px"'))
    # branch 2: lobe layer
    k = 0.27
    _fw = SIZES["ex_f"][0] * 0.27                                  # f(x) glyph width
    _xw = 88 * SIZES["ex_fx"][0] / SIZES["ex_fx"][1]               # fixel image width
    _span = _fw / 2 + 122 + 252 + _xw / 2                          # f(x) centre -> right edge of the fixels
    fx = BX + BW / 2 - (_fw / 2 + _span) / 2 + _fw / 2           # centre the row f(x) .. fixels in the lobe block
    fl = fx - SIZES["ex_f"][0] * k / 2                             # left edge of the f(x) glyph
    s.append(path(f"M {ex} {cy + 14} H {jx - rc} Q {jx} {cy + 14} {jx} {cy + 14 + rc} V {ly - rc} Q {jx} {ly} {jx + rc} {ly} H {BX - 2}", LAV_A, 1.8))
    s.append(t(BX + 16, lb_top + 24, "Lobe layer", "b", "start"))
    s.append(imgc("ex_f", fx, ly, w=SIZES["ex_f"][0] * k))
    s.append(t(fx, ly + 68, "f(x)", "mi", extra=f'style="font-size:20px;fill:{GRN_D}"'))
    lx = fx + 122
    ys = (ly - 46, ly + 12, ly + 52)
    for yy in ys:
        s.append(f'<line x1="{fx + 46}" y1="{ly}" x2="{lx - 48}" y2="{yy}" stroke="#c8c8c8" stroke-width="1" stroke-dasharray="3 3"/>')
    for n, yy, kk in zip(("ex_l0", "ex_l1", "ex_l2"), ys, (0.8, 1, 1)):   # yellow drawn at 80 % to save height
        s.append(imgc(n, lx, yy, w=SIZES[n][0] * k * kk))
    for yy, v in zip(ys, PI):
        s.append(t(lx + 52, yy + 6, f"π = {v:.2f}", "pi", "start"))
    s.append(label(lx + 20, ly + 86, "Lobes", "shell-independent"))
    fxx = lx + 252
    s.append(line(lx + 132, ly, fxx - _xw / 2 - 12, ly, INK, 1.7))   # arrow tip clear of the fixel image
    s.append(imgc("ex_fx", fxx, ly, h=88))
    s.append(label(fxx, ly + 86, "Fixels"))
    # training loop back into the field
    yb = H - 44
    vx = ex + 22                                                  # loop riser, left of the branch risers
    r, ye_ = 12, cy + 70                                           # corner radius; height where the loop re-enters the field box
    s.append(path(f"M {lx + 20} {lb_bot} V {yb - r} Q {lx + 20} {yb} {lx + 20 - r} {yb} H {vx + r} "
                  f"Q {vx} {yb} {vx} {yb - r} V {ye_ + 8} Q {vx} {ye_} {vx - 8} {ye_} H {ex + 1}", LAV_A, 1.5, "7 5"))
    s.append(t((lx + 20 + vx) / 2, yb + 22, "training: sparsity + separation on lobes", "g", extra=f'style="fill:{LAV_A};font-weight:700"'))
    if VAR == "D":                                                # top training loop, mirror of the bottom one (card coords)
        yt, xs, yet = 426, pcx, cy - 70 + DD
        s.append(path(f"M {xs} {ub_top + DD} V {yt + r} Q {xs} {yt} {xs - r} {yt} H {vx + r} "
                      f"Q {vx} {yt} {vx} {yt + r} V {yet - 8} Q {vx} {yet} {vx - 8} {yet} H {ex + 1}", LAV_A, 1.5, "7 5"))
        s.append(t((xs + vx) / 2, yt - 10, "training: data fit weighted by a learned σ per shell", "g", extra=f'style="fill:{LAV_A};font-weight:700"'))
        top = s.pop(-2), s.pop(-1)
        s = s[:ic] + [f'<g transform="translate(0,{DD})">'] + s[ic:] + ["</g>"] + list(top[::-1])
    s = s[:ib] + [f'<g transform="translate(0,{-DY})">'] + s[ib:] + ["</g>"]
    return svg(W, H - DY + DD, "".join(s), [INK, BLUE_A, LAV_A, GRN_D, ORNG_A, PBLUE, CARD_A_ARR, CARD_B_ARR, ROSE], f"figure1_mock{VAR}")


c1 = json.load(open(HERE / "assets" / "c1_meta.json"))
_g = Image.open(HERE / "assets" / "c1_b_grid.png").getchannel("A").point(lambda v: 255 if v > 8 else 0).getbbox()
_q = c1["grid_query_px"]
GRID_Q = (_q[0] - (_g[0] - 6), _q[1] - (_g[1] - 6))
(HERE / f"figure1_mock{VAR}_n10.svg").write_text(fig1(c1["exploded"]["pi_sorted"]))
print("ok")
