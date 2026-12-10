"""INR-MSMT-CSD single shell (paper's inr_msmtcsd_ss: experiments/baselines_v14/inr_csd_single_v14.py, imported unchanged)
on an LA5c subject. Only module globals are redirected, as midl_paper/methods/common/run_inr.py does:
  ROOT -> $L/inr_fake/<W name>/root, whose results_v14/<S>/ss1000 links to $W/<S>/runs  (out = $W/<S>/runs/inr_msmtcsd_ss)
  E    -> $L/inr_fake/<W name>/E, whose staged/<S> links to $W/<S>/staged                (scratch E/work)
Response: the b1000 row of $W/<S>/runs/msmt_csd/wm.txt = a copy of staged/ss1000/wm.txt (dhollander on b0 + train,
the same file the paper's ss1000 msmt_csd run provides). Usage: W=... $PY scripts/run_inr_la5c.py <sub> [--epochs 30]"""
import importlib.util
import os
import shutil
import sys
from pathlib import Path

L = Path(os.environ["L"])
W = Path(os.environ["W"])
S = sys.argv[1]
F = L / "inr_fake" / W.name
(F / "root/results_v14" / S).mkdir(parents=True, exist_ok=True)
(F / "E/staged").mkdir(parents=True, exist_ok=True)
q = F / "root/results_v14" / S / "ss1000"
if not q.is_symlink():
    os.symlink(W / S / "runs", q)
q = F / "E/staged" / S
if not q.is_symlink():
    os.symlink(W / S / "staged", q)
(W / S / "runs/msmt_csd").mkdir(parents=True, exist_ok=True)
shutil.copy(W / S / "staged/ss1000/wm.txt", W / S / "runs/msmt_csd/wm.txt")
spec = importlib.util.spec_from_file_location("inr_single", Path(__file__).resolve().parents[2] / "methods/baselines/inr_msmtcsd/inr_csd_single_v14.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
mod.ROOT, mod.E = F / "root", F / "E"
sys.argv = [sys.argv[0], "--subject", S, "--tag", "ss1000", "--name", "inr_msmtcsd_ss", *sys.argv[2:]]
mod.main()
