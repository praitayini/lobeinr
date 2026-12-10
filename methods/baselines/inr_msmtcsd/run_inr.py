"""INR-MSMT-CSD (Hendriks et al. 2025, github tomhend/MSMT-CSD_INR commit 60afcc8, upstream code unmodified) on a
midl_paper staged setting, through the same wrappers as the held-out runs:
  multi-shell  : experiments/baselines_v9/inr_msmtcsd.py (= baselines_v14/inr_msmtcsd_v14.py recipe: Fourier features
                 sigma 4 / 5000, 4 x 1024 ReLU MLP, lmax 8, lr 1e-4, StepLR 0.99, 30 epochs, batch 500, fixed dhollander
                 WM/GM/CSF responses from runs/<S>/<T>/msmt_csd, b0 + train volumes)
  single-shell : experiments/baselines_v14/inr_csd_single_v14.py (upstream single-shell example_config.yaml: WM fODF only,
                 no b0 term; response = the shell's row of runs/<S>/<T>/msmt_csd/wm.txt)
Only module globals are redirected (as inr_msmtcsd_v14.py does): outputs -> runs/<S>/<T>/<name>/, data -> data/<S>/staged/<T>.
Usage: run_inr.py {multi|single} --subject S --tag T [--seed k] [--name inr_msmtcsd] [--epochs 30]
"""
import importlib.util
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MP = Path(os.environ["MP"])
FAKE = MP / "methods/common/fakeroot"
for d in ("results_v8", "results_v14"):
    p = FAKE / d
    if not p.is_symlink():
        FAKE.mkdir(parents=True, exist_ok=True)
        os.symlink(MP / "runs", p)
kind = sys.argv.pop(1)
src = {"multi": ROOT / "inr_msmtcsd.py",
       "single": ROOT / "inr_csd_single_v14.py"}[kind]
spec = importlib.util.spec_from_file_location("inr_" + kind, src)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
mod.ROOT = FAKE
if kind == "multi":
    _load = mod.load_subject_tag
    mod.load_subject_tag = lambda s, t: _load(MP / "data" / s / "staged" / t, t)
    mod.HERE = MP / "methods/inr_msmtcsd"          # scratch: methods/inr_msmtcsd/work/<name>/<S>_<T>
else:
    E = MP / "methods/inr_msmtcsd_ss/fakeE"        # E/staged/<S> -> data/<S>/staged ; scratch E/work
    (E / "staged").mkdir(parents=True, exist_ok=True)
    for s in (MP / "data").glob("hcp_sub*"):
        q = E / "staged" / s.name
        if not q.is_symlink():
            os.symlink(s / "staged", q)
    mod.E = E
mod.main()
