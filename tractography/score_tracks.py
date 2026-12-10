"""phase-2 copy (topup data; NEW reference TractSeg only) of the midl_paper copy of b_midl/r2b_seeds/code/score_tracks.py; only change: the TractSeg reference falls back to
midl_paper/tracto/work/tractseg/<S>/reference for new subjects.
Score tractograms against a reference tractogram of the same size, with the downstream/ (tract_fp.py + ifod2_v14.py +
tck_geom.py) definitions. Per TractSeg reference bundle (72): candidates = endpoints in the bundle's begin/end masks
(dilated 1 voxel, either order); assigned = candidates with >= 50% points in the dilated bundle mask; wrong_route =
1 - assigned/candidates; off_mask = share of assigned streamlines' points outside the undilated mask; fp_vox = share of
their visited voxels outside it; tdi_dice = Dice of binarized TDIs of assigned streamlines over the reference bundles with >= 10 assigned
streamlines (a method bundle with < 10 scores 0). Whole brain TDI
Dice; turn60 = tck_geom.py frac_maxturn_gt60.
Usage: score.py S REF_TCK OUT_DIR NAME=TCK [NAME=TCK ...]   (writes OUT_DIR/NAME.json, skips existing; ref cached)"""
import json
import os
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ["DATA_ROOT"])
MPR = DATA / "midl_paper"
sys.path.insert(0, str(ROOT))
from ifod2_v14 import Tracks, bundle_masks, ranges  # noqa: E402

GEOM = ROOT / "tck_geom.py"
FOCUS = ["CST_left", "CST_right", "CC", "SLF_I_left", "SLF_II_left", "SLF_III_left", "AF_left", "SLF_I_right",
         "SLF_II_right", "SLF_III_right", "AF_right"]
S, ref_tck, od = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
runs = [x.split("=", 1) for x in sys.argv[4:]]
runs = [(n, Path(p)) for n, p in runs if not (od / f"{n}.json").exists()]
if not runs:
    sys.exit(0)
od.mkdir(parents=True, exist_ok=True)
img = nib.load(str(DATA / f"data_v14/{S}/ref/wm_mask_fa02.nii.gz"))
_ts = MPR / f"tracto/work/tractseg/{S}/reference"
if not (_ts / "endings_segmentations").exists():  # new subjects: reference TractSeg built under midl_paper
    raise SystemExit(f"no reference TractSeg {_ts}")
B = bundle_masks(_ts)
assert len(B) == 72


def per_bundle(T):
    per, tdis = {}, {}
    for b, v in B.items():
        bf, ef, mf = v["b"].ravel(), v["e"].ravel(), v["mask_d"].ravel()
        cand = np.flatnonzero((bf[T.start] & ef[T.end]) | (ef[T.start] & bf[T.end]))
        d = {"n_cand": int(len(cand)), "n_assigned": 0}
        if len(cand) == 0:
            per[b] = d
            continue
        pt = ranges(T.off[cand], T.len[cand])
        inside = np.add.reduceat(mf[T.vid[pt]].astype(np.int64), np.concatenate([[0], np.cumsum(T.len[cand])[:-1]]))
        ok = inside >= 0.5 * T.len[cand]
        idx = cand[ok]
        d.update(n_assigned=int(len(idx)), wrong_route=float(1 - ok.mean()))
        if len(idx) >= 10:
            pa = ranges(T.off[idx], T.len[idx])
            mu = v["mask"].ravel()
            d["off_mask"] = float(1 - mu[T.vid[pa]].mean())
            vis = np.unique(T.vid[pa])
            d["fp_vox"] = float(1 - mu[vis].mean())
            tdis[b] = T.tdi(idx) > 0
        per[b] = d
    return per, tdis


def dice(a, b):
    return float(2 * (a & b).sum() / max(a.sum() + b.sum(), 1))


def geom(tck, out):
    if not out.exists():
        subprocess.run([sys.executable, str(GEOM), str(tck), str(out)], check=True, capture_output=True)
    return json.loads(out.read_text())


cache = od / "_ref.npz"
R = Tracks(ref_tck, img)
rper, rtdi = per_bundle(R)
rwb = R.tdi() > 0
rgeom = geom(ref_tck, od / "_ref_geom.json")
del R


def summarize(per, ref_per):
    s = {}
    for tag, bl in (("all", list(B)), ("focus", FOCUS)):
        v = [per[b] for b in bl if "off_mask" in per[b]]
        s[f"{tag}_wrong"] = float(np.mean([x["wrong_route"] for x in v]))
        s[f"{tag}_off"] = float(np.mean([x["off_mask"] for x in v]))
        s[f"{tag}_fpvox"] = float(np.mean([x["fp_vox"] for x in v]))
        s[f"{tag}_nratio"] = float(np.median([per[b]["n_assigned"] / ref_per[b]["n_assigned"] for b in bl
                                              if ref_per[b]["n_assigned"] >= 10]))
        dd = [per[b]["tdi_dice"] for b in bl if "tdi_dice" in per[b]]
        if dd:
            s[f"{tag}_dice"] = float(np.mean(dd))
            s[f"{tag}_n_dice"] = len(dd)
    return s


if not (od / "_reference.json").exists():
    rs = summarize(rper, rper)
    rs["turn60"] = rgeom["frac_maxturn_gt60"]
    (od / "_reference.json").write_text(json.dumps({"summary": rs, "per_bundle": rper}, indent=1))
for name, tck in runs:
    T = Tracks(tck, img)
    per, tdis = per_bundle(T)
    # one bundle set per subject for every method: the reference bundles with >= 10 assigned streamlines; a method
    # bundle with < 10 assigned streamlines (no TDI) scores Dice 0 instead of being dropped from the mean
    for b in per:
        if b in rtdi and rper[b]["n_assigned"] >= 10:
            per[b]["tdi_dice"] = dice(rtdi[b], tdis[b]) if b in tdis else 0.0
    s = summarize(per, rper)
    s["wb_dice"] = dice(rwb, T.tdi() > 0)
    s["n_streamlines"] = int(T.n)
    s["mean_len_pts"] = float(T.len.mean())
    del T
    g = geom(tck, od / f"{name}_geom.json")
    s["turn60"] = g["frac_maxturn_gt60"]
    s["length_mean"] = g["length_mean"]
    (od / f"{name}.json").write_text(json.dumps({"subject": S, "tck": str(tck), "ref": str(ref_tck), "summary": s,
                                                 "per_bundle": per}, indent=1))
    print(S, name, " ".join(f"{k} {v:.4f}" for k, v in s.items() if isinstance(v, float)), flush=True)
