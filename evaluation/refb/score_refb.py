"""eval/score.py, unchanged, scored against the second reference data/<S>/ref_b1000 (full-data b0 + b1000 2-tissue MSMT-CSD;
eval/refb/build_ref_b1000.sh). Only module paths are redirected: ROOT -> eval/refb/fake/root whose data_v14/<S>/ref links to
data/<S>/ref_b1000; MP -> eval/refb/fake/mp whose runs/ and data/ link to the real ones and whose eval/work and results/ are
separate (no cache of the 3-shell reference is reused); BM -> eval/refb/fake/bm (code dirs heldout_r2b, idea2 linked, no
fiberscore ref-fixel cache). Results: results_refb/<S>/<T>/<M>/metrics.json (= eval/refb/fake/mp/results).
Usage: score_refb.py S SETTING METHOD [--nt k] [--force]   (steps fixed: refit,fodf,fixel,tracking_fod,lobe2,sweep)"""
import importlib.util
import os
import sys
from pathlib import Path
MPR = Path(os.environ["MP"])
X = MPR / "eval/refb/fake"
S = sys.argv[1]
for d in ("root/data_v14", "mp/eval/work", "mp/results", "bm"):
    (X / d).mkdir(parents=True, exist_ok=True)
for link, tgt in ((X / "mp/runs", MPR / "runs"), (X / "mp/data", MPR / "data"),
                  (X / "bm/heldout_r2b", Path(__file__).resolve().parents[2] / "shared/needlet_v14/b_midl/heldout_r2b"),
                  (X / "bm/idea2", Path(__file__).resolve().parents[2] / "shared/needlet_v14/b_midl/idea2")):
    if not link.is_symlink():
        os.symlink(tgt, link)
# the signal mask is reference-independent: reuse the real one (score.py reads common/<S>/signal_mask.*)
cs = X / "mp/eval/work/score/common" / S
cs.mkdir(parents=True, exist_ok=True)
for f in ("signal_mask.nii.gz", "signal_mask.json"):
    src = MPR / "eval/work/score/common" / S / f
    if src.exists() and not (cs / f).exists():
        os.symlink(src, cs / f)
q = X / "root/data_v14" / S
q.mkdir(exist_ok=True)
if not (q / "ref").is_symlink():
    os.symlink(MPR / "data" / S / "ref_b1000", q / "ref")
if not (MPR / "data" / S / "ref_b1000/fod/wmfod.nii.gz").exists():
    sys.exit(f"no {MPR}/data/{S}/ref_b1000 (run evaluation/refb/build_ref_b1000.sh {S})")
spec = importlib.util.spec_from_file_location("score", Path(__file__).resolve().parents[1] / "score.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
m.ROOT, m.MP, m.BM = X / "root", X / "mp", X / "bm"
m.DATA = X / "root"  # hcp_topup score.py reads the reference from DATA
if "--steps" not in sys.argv:
    sys.argv += ["--steps", "refit,fodf,fixel,tracking_fod,lobe2,sweep"]
m.main()
