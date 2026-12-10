"""Replace the padded work/<S>/fixels_{F,B,C}.npz and consensus.npz by compact compressed copies in results/fixels/<S>/:
per WM voxel (flat mask order) the fixel count, and per valid fixel (afd-sorted within voxel) direction, afd, disp,
and for F the consensus / in-B / in-C flags. Verifies the round trip before deleting the padded files."""
import sys
from pathlib import Path

import numpy as np

H = Path.home() / "consensus_ref"
S = sys.argv[1]
W, O = H / "work" / S, H / "results/fixels" / S
O.mkdir(parents=True, exist_ok=True)
c = dict(np.load(W / "consensus.npz"))
for h in ("F", "B", "C"):
    z = dict(np.load(W / f"fixels_{h}.npz"))
    v = z["afd"] > 0
    assert (v.sum(1) == z["count"]).all() and (v[:, :-1] | ~v[:, 1:]).all()   # valid fixels first, count matches
    out = {"count": z["count"].astype(np.uint8), "dirs": z["dirs"][v], "afd": z["afd"][v], "disp": z["disp"][v]}
    if h == "F":
        out.update(consensus=c["cons"][v], in_B=c["hit_B"][v], in_C=c["hit_C"][v])
    np.savez_compressed(O / f"fixels_{h}.npz", **out)
    r = dict(np.load(O / f"fixels_{h}.npz"))
    assert np.array_equal(r["dirs"], z["dirs"][v]) and np.array_equal(r["afd"], z["afd"][v])
    (W / f"fixels_{h}.npz").unlink()
np.savez_compressed(O / "crossings.npz", ccross=c["ccross"], sep=c["sep"], lobe1_mapped=c["lobe1_mapped"],
                    lobe2_mapped=c["lobe2_mapped"])
(W / "consensus.npz").unlink()
print(S, "compact", sum(p.stat().st_size for p in O.iterdir()) // 10**6, "MB")
