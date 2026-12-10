"""Nested multi-shell q-space renders for figure1_ms (software GL, CPU), same look as render_fig2b.shell_scene.

Shells are concentric translucent spheres with radius = sqrt(b / 3000) (i.e. proportional to q), b0 is the centre bead.
ms_a_meas : input run, the 6 fitted directions per shell (shell colour, with sticks from the centre) + b0.
ms_a_dense: the reference runs, every direction per shell (60 / 61 / 60) + b0.
ms_b_pred : input run, every non-fitted direction predicted (green) + the 6 fitted per shell (shell colour) + b0.
Writes PNGs and ms_meta.json (all directions and counts used) to ./out/.
"""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import glyphs as G  # noqa: E402,I001  (Mesa EGL env)
import numpy as np  # noqa: E402
from fury import actor  # noqa: E402

S = "hcp_sub102816"
ROOT = Path(os.environ["ANGULAR_SR"])
WORK = HERE.parent / "work"
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
GVIEW = np.array([0.55, -0.75, -0.38])                     # same view as the single-shell renders of figure 1
SHELLS = (1000, 2000, 3000)
SCOL = {1000: (0.612, 0.702, 0.800), 2000: (0.337, 0.471, 0.624), 3000: (0.122, 0.227, 0.373)}  # light -> dark
SFILL = {1000: 0.20, 2000: 0.15, 3000: 0.12}               # sphere opacity per shell
B0COL = (0.30, 0.30, 0.30)
PCOL = {1000: (0.66, 0.84, 0.63), 2000: (0.37, 0.68, 0.39), 3000: (0.18, 0.49, 0.23)}  # predicted, light -> dark
RAD = {b: float(np.sqrt(b / 3000.0)) for b in SHELLS}


def unit(v):
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def scene(beads, sticks=()):
    s = G.scene()
    t = np.linspace(0, 2 * np.pi, 240)
    for b in SHELLS[::-1]:
        r = RAD[b]
        s.add(actor.sphere(np.zeros((1, 3)), mix(SCOL[b], 0.15), radii=r * 0.985, phi=60, theta=60, opacity=SFILL[b]))
        ring = r * np.stack([np.cos(t), np.sin(t), 0 * t], 1)
        s.add(G.sticks(ring[:-1], ring[1:], SCOL[b], 0.006))     # equator of each shell, in its colour
    for v, col, rad in beads:
        if len(v):
            s.add(actor.sphere(v, col, radii=rad, phi=24, theta=24))
    for v, col in sticks:
        s.add(G.sticks(np.zeros_like(v), v * 0.97, col, 0.012))
    up = np.array([0, 0, 1.0]) - GVIEW * (GVIEW[2] / (GVIEW @ GVIEW))
    G.set_camera(s, np.zeros(3), GVIEW, up, parallel_scale=1.18, dist=10)
    return s


def mix(c, t):
    return tuple(x + (1 - x) * t for x in c)


def main():
    z2 = dict(np.load(WORK / f"fig2_{S}.npz"))
    bval, bvec, role = z2["g_bval"], z2["g_bvec"], z2["g_role"]
    R = ROOT / "data_v14" / S / "ref"
    rb, rv = np.loadtxt(R / "dwi.bval"), np.loadtxt(R / "dwi.bvec")
    rv = rv.T if rv.shape[0] == 3 else rv
    shell = lambda bb, b: np.abs(bb - b) < 100  # noqa: E731
    b0 = [(np.zeros((1, 3)), B0COL, 0.055)]
    meta = {"subject": S, "radius_rule": "r = sqrt(b/3000) (proportional to q)", "view": GVIEW.tolist(),
            "shell_rgb": {str(b): SCOL[b] for b in SHELLS}, "pred_rgb": {str(b): PCOL[b] for b in SHELLS}, "input": {}, "reference": {}}
    meas, stk, pred, dense = [], [], [], []
    for b in SHELLS:
        sel = shell(bval, b)
        tr = unit(bvec[sel & (role == "train")]) * RAD[b]
        ot = unit(bvec[sel & ((role == "val") | (role == "test"))]) * RAD[b]
        rd = unit(rv[shell(rb, b)]) * RAD[b]
        meas.append((tr, SCOL[b], 0.075))
        stk.append((tr, SCOL[b]))
        pred.append((ot, PCOL[b], 0.05))
        dense.append((rd, SCOL[b], 0.036))
        meta["input"][str(b)] = {
            "train_idx": np.nonzero(sel & (role == "train"))[0].tolist(),
            "val_idx": np.nonzero(sel & (role == "val"))[0].tolist(),
            "test_idx": np.nonzero(sel & (role == "test"))[0].tolist(),
            "train_bvec": unit(bvec[sel & (role == "train")]).round(5).tolist(),
            "bvals": sorted(set(bval[sel].round().astype(int).tolist()))}
        meta["reference"][str(b)] = {"n": int(shell(rb, b).sum()), "bvec": unit(rv[shell(rb, b)]).round(5).tolist()}
    meta["input"]["b0_idx"] = np.nonzero(role == "b0")[0].tolist()
    meta["reference"]["n_b0"] = int((rb < 100).sum())
    meta["reference"]["n_volumes"] = int(len(rb))
    meta["input"]["n_volumes_run"] = int(len(bval))
    G.snap(scene(b0 + meas, stk), OUT / "ms_a_meas.png", (800, 800), transparent=True)
    G.snap(scene(b0 + dense), OUT / "ms_a_dense.png", (800, 800), transparent=True)
    G.snap(scene(b0 + pred + meas, stk), OUT / "ms_b_pred.png", (800, 800), transparent=True)
    # isotropic and WM response functions of the reference fit (MRtrix amp2response output), per shell
    resp = {}
    for n in ("wm", "gm", "csf"):
        lines = [ln for ln in (R / "fod" / f"{n}.txt").read_text().splitlines() if ln.strip() and not ln.startswith("#")]
        resp[n] = [[float(x) for x in ln.split()] for ln in lines]
    meta["response"] = {"shells_b": [0, 998, 1997, 2995], "source": str(R / "fod"), **resp}
    (OUT / "ms_meta.json").write_text(json.dumps(meta, indent=1))
    print({b: (len(meta["input"][str(b)]["train_idx"]), len(meta["input"][str(b)]["val_idx"]),
               len(meta["input"][str(b)]["test_idx"]), meta["reference"][str(b)]["n"]) for b in SHELLS})


if __name__ == "__main__":
    main()
