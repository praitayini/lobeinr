"""Consensus (reliable) reference for one subject, with evaluation/consensus/score_consensus.py prep()
imported unchanged (read only). Only its paths are redirected:
  reference  T/data_v14/<S>/ref  -> $DATA_ROOT/data_v14/<S>/ref (fod/wmfod = full B+C reference;
             halves/wmfod_dir96 = B-only, halves/wmfod_dir97 = C-only, rebuilt by phase 1 on the new data)
  sharp-peak cache  H/data/paper/eval/work/<S>/sharpref.npz -> midl_paper/eval/work/<S>/sharpref.npz (phase-1 prebuilt)
  work / output     H = phase2/consensus (work/<S>, results/fixels/<S>)
Then compacts the padded fixel arrays exactly as evaluation/consensus/compact_fixels.py (results/fixels/<S>/
fixels_{F,B,C}.npz, crossings.npz) and keeps reliability.json. Usage: consensus_prep.py <S>"""
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

S = sys.argv[1]
MP = Path(os.environ["MP"])
H = MP / "phase2/consensus"
sys.path.insert(0, str(Path(__file__).resolve().parent / "consensus"))
import score_consensus as sc  # noqa: E402

link = H / "data/paper/eval/work"
link.parent.mkdir(parents=True, exist_ok=True)
if not link.is_symlink():
    link.symlink_to(MP / "eval/work")
sc.H = H
sc.T = Path(os.environ["DATA_ROOT"])
O = H / "results/fixels" / S
if (O / "crossings.npz").exists():
    print(S, "consensus exists")
    sys.exit(0)
sc.prep(S)
W = H / "work" / S
O.mkdir(parents=True, exist_ok=True)
c = dict(np.load(W / "consensus.npz"))
for h in ("F", "B", "C"):
    z = dict(np.load(W / f"fixels_{h}.npz"))
    v = z["afd"] > 0
    assert (v.sum(1) == z["count"]).all() and (v[:, :-1] | ~v[:, 1:]).all()
    out = {"count": z["count"].astype(np.uint8), "dirs": z["dirs"][v], "afd": z["afd"][v], "disp": z["disp"][v]}
    if h == "F":
        out.update(consensus=c["cons"][v], in_B=c["hit_B"][v], in_C=c["hit_C"][v])
    np.savez_compressed(O / f"fixels_{h}.npz", **out)
    r = dict(np.load(O / f"fixels_{h}.npz"))
    assert np.array_equal(r["dirs"], z["dirs"][v]) and np.array_equal(r["afd"], z["afd"][v])
np.savez_compressed(O / "crossings.npz", ccross=c["ccross"], sep=c["sep"], lobe1_mapped=c["lobe1_mapped"],
                    lobe2_mapped=c["lobe2_mapped"])
shutil.copy(W / "reliability.json", O / "reliability.json")
rel = json.loads((W / "reliability.json").read_text())
print(S, "consensus done", {k: rel[k] for k in ("n_wm", "n_ref_fixels", "ref_fixels_consensus")})
