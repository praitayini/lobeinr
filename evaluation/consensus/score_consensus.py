"""Consensus-reference re-score of the paper held-out evaluation (definitions: RESULTS.md, committed first).

prep S          full / B-only / C-only reference fixels (fod2fixel defaults, WM), consensus flags, sharp-lobe mapping
sweep S RUN     refit fODF fod2fixel sweep (score.py THR, fe.f2f) scored vs the original and the consensus reference
Fixel parsing = fe.parse_fixels; matching / false fixels = fixel_val_v14.match / metrics (25 deg); rec2 = score.py
sweep.rec2; sharp crossings = the paper eval/work/<S>/sharpref.npz cache.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np

H = Path(os.environ["CONS_ROOT"])
sys.path.insert(0, str(Path(__file__).resolve().parent / "orig"))
import fixel_val_v14 as fv  # noqa: E402  (pure numpy: match, metrics; MRtrix path unused)

MR = os.environ["MRTRIX_BIN"] + "/"
T = Path(os.environ["DATA_ROOT"])
MAXF = fv.MAXF
THR = (0.02, 0.04, 0.06, 0.08, 0.1, 0.12, 0.15, 0.2, 0.25, 0.3, 0.4)   # score.py
BINS = {"30-45": (30, 45), "45-60": (45, 60), ">=60": (60, 90.1)}     # score_dc.py / lobeinr_ref_reliability
CONS_DEG = 20.0


def paths(S):
    R = T / "data_v14" / S / "ref"
    return R, R / "wm_mask_fa02.nii.gz", H / "work" / S


def run(c):
    subprocess.run([str(x) for x in c], check=True)


def parse_fixels(out: Path, m: np.ndarray) -> dict:
    """fe.parse_fixels (strides forced positive, sorted by afd)."""
    run([MR + "mrconvert", out / "index.mif", out / "index.nii", "-quiet", "-force"])
    for f in ("directions", "afd", "disp"):
        run([MR + "mrconvert", out / f"{f}.mif", out / f"{f}.nii", "-strides", "1,2,3", "-quiet", "-force"])
    idx = np.asarray(nib.load(str(out / "index.nii")).dataobj)[m]
    d = np.asarray(nib.load(str(out / "directions.nii")).dataobj, np.float32).reshape(-1, 3)
    afd = np.asarray(nib.load(str(out / "afd.nii")).dataobj, np.float32).reshape(-1)
    disp = np.asarray(nib.load(str(out / "disp.nii")).dataobj, np.float32).reshape(-1)
    V = idx.shape[0]
    D, A, Sd = np.zeros((V, MAXF, 3), np.float32), np.zeros((V, MAXF), np.float32), np.zeros((V, MAXF), np.float32)
    cnt = idx[:, 0].astype(int)
    assert cnt.max(initial=0) <= MAXF, f"{cnt.max()} fixels in a voxel > MAXF={MAXF}"
    for j in range(MAXF):
        sel = cnt > j
        o = idx[sel, 1].astype(int) + j
        D[sel, j], A[sel, j], Sd[sel, j] = d[o], afd[o], disp[o]
    order = np.argsort(-A, 1)
    return {"dirs": np.take_along_axis(D, order[..., None], 1), "afd": np.take_along_axis(A, order, 1),
            "disp": np.take_along_axis(Sd, order, 1), "count": cnt}


def f2f(fod: Path, mpath: Path, m: np.ndarray, work: Path, thr: float | None, nt: int = 2) -> dict:
    """fe.f2f (thr None = fod2fixel defaults, as fixel_val_v14.fixels); work dir removed after parsing."""
    out = work / ("default" if thr is None else f"thr{thr:g}")
    if out.exists():
        shutil.rmtree(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    extra = [] if thr is None else ["-fmls_peak_value", f"{thr:g}"]
    run([MR + "fod2fixel", fod, out, "-mask", mpath, "-afd", "afd.mif", "-disp", "disp.mif", *extra, "-quiet",
         "-nthreads", str(nt)])
    r = parse_fixels(out, m)
    shutil.rmtree(out)
    return r


def match_at(deg, *a):
    old, fv.MATCH = fv.MATCH, deg
    try:
        return fv.match(*a)
    finally:
        fv.MATCH = old


def angles(xd, ok, u):
    return np.where(ok, np.rad2deg(np.arccos(np.clip(np.abs(np.einsum("nkc,nc->nk", xd, u)), 0, 1))), 90.0)


def save_fx(p: Path, f: dict):
    np.savez(p, dirs=f["dirs"], afd=f["afd"], disp=f["disp"], count=f["count"])


def load_fx(p: Path) -> dict:
    return dict(np.load(p))


def prep(S):
    R, mpath, W = paths(S)
    W.mkdir(parents=True, exist_ok=True)
    m = nib.load(str(mpath)).get_fdata() > 0
    fx = {}
    for h, fod in (("F", R / "fod/wmfod.nii.gz"), ("B", R / "halves/wmfod_dir96.nii.gz"), ("C", R / "halves/wmfod_dir97.nii.gz")):
        p = W / f"fixels_{h}.npz"
        if not p.exists():
            save_fx(p, f2f(fod, mpath, m, W / "tmp_prep", None, nt=8))
        fx[h] = load_fx(p)
    Fv = fx["F"]["afd"] > 0
    hit = {}
    for h in ("B", "C"):
        mi, _ = match_at(CONS_DEG, fx["F"]["dirs"], Fv, fx[h]["dirs"], fx[h]["afd"] > 0)
        hit[h] = (mi >= 0) & Fv
    cons = hit["B"] & hit["C"]
    # sharp crossings -> full-reference fixels (rec2 rule applied to F)
    z = dict(np.load(H / "data/paper/eval/work" / S / "sharpref.npz"))
    NWM = int(m.sum())
    idx = np.arange(NWM)[::3]
    assert len(z["cross"]) == len(idx)
    cross = z["cross"]
    rd = z["rdirs"][cross]
    xd, ok = fx["F"]["dirs"][idx][cross], Fv[idx][cross]
    a1, a2 = angles(xd, ok, rd[:, 0]), angles(xd, ok, rd[:, 1])
    j1, j2 = a1.argmin(1), a2.argmin(1)
    l1 = a1.min(1) < CONS_DEG
    l2 = (a2.min(1) < CONS_DEG) & (j2 != j1)
    cc = cons[idx][cross]
    n = np.arange(len(j1))
    ccross = l1 & l2 & cc[n, j1] & cc[n, j2]
    sep = np.rad2deg(np.arccos(np.clip(np.abs(np.einsum("nc,nc->n", rd[:, 0], rd[:, 1])), 0, 1)))
    np.savez(W / "consensus.npz", cons=cons, hit_B=hit["B"], hit_C=hit["C"], ccross=ccross, sep=sep, lobe1_mapped=l1,
             lobe2_mapped=l2)
    # reliability
    weak = z["weak"]
    rel = {"n_wm": NWM, "n_ref_fixels": int(Fv.sum()), "ref_fixels_consensus": float(cons[Fv].mean()),
           "ref_fixels_in_B": float(hit["B"][Fv].mean()), "ref_fixels_in_C": float(hit["C"][Fv].mean()),
           "n_B_fixels": int((fx["B"]["afd"] > 0).sum()), "n_C_fixels": int((fx["C"]["afd"] > 0).sum())}
    # fixel-level by rank: dominant vs non-dominant reference fixels
    rk = np.arange(MAXF)[None, :]
    rel["ref_fixel1_consensus"] = float(cons[:, 0][Fv[:, 0]].mean())
    rel["ref_fixel2plus_consensus"] = float(cons[(rk >= 1) & Fv].mean())
    for name, sel in classes(weak, sep).items():
        rel[name] = {"n": int(sel.sum()), "consensus": float(ccross[sel].mean()) if sel.any() else None,
                     "lobe2_mapped_to_F": float(l2[sel].mean()) if sel.any() else None}
    (W / "reliability.json").write_text(json.dumps(rel, indent=1))
    print(S, json.dumps({k: v for k, v in rel.items() if k.startswith(("weak", "ref_fixels_cons"))}), flush=True)


def classes(weak, sep):
    out = {"all crossings": np.ones_like(weak), "all weak": weak.copy()}
    for k, (lo, hi) in BINS.items():
        b = (sep >= lo) & (sep < hi)
        out[f"weak {k}"] = weak & b
        out[f"strong {k}"] = ~weak & b
    return out


def sweep(S, M):
    R, mpath, W = paths(S)
    out_p = W / f"sweep_{M}.json"
    if out_p.exists():
        return
    m = nib.load(str(mpath)).get_fdata() > 0
    F = load_fx(W / "fixels_F.npz")
    c = dict(np.load(W / "consensus.npz"))
    z = dict(np.load(H / "data/paper/eval/work" / S / "sharpref.npz"))
    NWM = int(m.sum())
    idx = np.arange(NWM)[::3]
    cross, weak, rd = z["cross"], z["weak"], z["rdirs"][z["cross"]]
    cl = classes(weak, c["sep"])
    Fv = F["afd"] > 0
    Fc = c["cons"]
    # consensus-only reference (sensitivity): uncertain fixels removed, re-sorted so valid fixels come first (match()
    # only scans the first K columns)
    o = np.argsort(-np.where(Fc, F["afd"], 0), 1, kind="stable")
    Fc_dirs = np.take_along_axis(np.where(Fc[..., None], F["dirs"], 0), o[..., None], 1)
    Fc_v = np.take_along_axis(Fc, o, 1)
    allw = np.ones(NWM, bool)
    fod = T / "midl_paper/eval/work" / S / "sp6" / M / "refit_brain/fod.nii.gz"
    pts = []
    t0 = time.time()
    for thr in THR:
        met = f2f(fod, mpath, m, W / f"tmp_{M}", thr)
        mv = met["afd"] > 0
        # original (paper): fe.score wm = fixel_val_v14.metrics over all WM
        orig = fv.metrics(F, met, allw)
        mi, _ = fv.match(F["dirs"], Fv, met["dirs"], mv)
        matched = mi >= 0
        false = float((mv.sum(1) - matched.sum(1)).mean())
        assert abs(false - orig["method_false_fixels_per_vox"]) < 1e-12
        neutral = float((matched & ~Fc).sum() / NWM)
        true_c = float((matched & Fc).sum() / NWM)
        mi_s, _ = fv.match(Fc_dirs, Fc_v, met["dirs"], mv)
        false_s = float((mv.sum(1) - (mi_s >= 0).sum(1)).mean())
        xd, ok = met["dirs"][idx][cross], mv[idx][cross]
        a1, a2 = angles(xd, ok, rd[:, 0]), angles(xd, ok, rd[:, 1])
        got = (a2.min(1) < 20) & (a2.argmin(1) != a1.argmin(1))
        p = {"thr": thr, "wm_false": orig["method_false_fixels_per_vox"], "neutral_per_vox": neutral,
             "true_consensus_per_vox": true_c, "wm_false_consensus_only_ref": false_s,
             "n_method_fixels_per_vox": float(mv.sum() / NWM)}
        for k, sel in cl.items():
            p[f"orig {k}"] = float(got[sel].mean()) if sel.any() else None
            cs = sel & c["ccross"]
            p[f"cons {k}"] = float(got[cs].mean()) if cs.any() else None
        p["n_cons_weak"] = int((weak & c["ccross"]).sum())
        pts.append(p)
    res = {"subject": S, "run": M, "fod": str(fod), "points": pts, "seconds": round(time.time() - t0)}
    # gate: original values == paper metrics.json sweep
    mj = json.loads((H / "data/paper/results" / S / "sp6" / M / "metrics.json").read_text())["sweep"]["refit_f2f"]
    assert list(mj["fmls_peak_value"]) == list(THR)
    dif = {"wm_false": max(abs(a - p["wm_false"]) for a, p in zip(mj["wm_false"], pts)),
           "lobe2_rec": max(abs(a - p["orig all crossings"]) for a, p in zip(mj["lobe2_rec"], pts)),
           "lobe2_rec_weak": max(abs(a - p["orig all weak"]) for a, p in zip(mj["lobe2_rec_weak"], pts))}
    res["gate_max_abs_diff_vs_paper"] = dif
    res["gate_pass"] = all(v < 1e-9 for v in dif.values())
    out_p.write_text(json.dumps(res, indent=1))
    print(S, M, "gate", res["gate_pass"], dif, res["seconds"], "s", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "prep":
        prep(sys.argv[2])
    elif sys.argv[1] == "sweep":
        sweep(sys.argv[2], sys.argv[3])
