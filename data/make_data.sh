#!/bin/bash
# Per-subject paper layout (data root = $DATA_ROOT, experiment root = $MP; config.sh):
#   data/<S>/ref        -> data_v14/<S>/ref           dir96+dir97 reference aligned to input/sp6 (+ fod, dti, shfit, halves)
#   data/<S>/input/<T>  -> data_v14/<S>/input/<T>     T = sp6, ss1000 (each its own leak-free PreQual chain)
#   data/<S>/staged/<T>                                stage.py (baselines_v14 stage_v14 + dhollander on b0 + train)
#   data/<S>/ref_b1000                                 eval/refb/build_ref_b1000.sh (b0 + b1000 2-tissue reference)
#   eval/work/score/common/<S>/signal_mask.*, eval/work/ref_fixels/<S>, eval/work/<S>/sharpref.npz   (prebuilt caches;
#   the scorer's other caches are built by score_v14 on first use)
# Usage: make_data.sh <S>        (settings whose input is finalized are staged; re-run after ss1000 is finalized)
set -euo pipefail
source "$(dirname "$0")/../config.sh"; lobeinr_env
S=$1; D=$MP/data/$S; R=$DATA_ROOT/data_v14/$S
[[ -f $R/ref/ref_qc.json && -f $R/input/sp6/test_moco.json ]] || { echo "$S: ref or input/sp6 not finalized"; exit 2; }
mkdir -p $D/input $D/staged
ln -sfn $R/ref $D/ref
for T in sp6 ss1000 sp9 sp12 sp18 sp24 sp30; do   # spN: hcp_sub102816 direction-count series only
  [[ -f $R/input/$T/test_moco.json ]] || continue
  ln -sfn $R/input/$T $D/input/$T
  [[ -f $D/staged/$T/csf.txt ]] || python $LOBEINR_REPO/data/stage.py $R/input/$T $D/staged/$T $T
done
C=$MP/eval/work/score/common/$S
[[ -f $C/signal_mask.nii.gz ]] || python $LOBEINR_REPO/data/signal_mask.py $S $C sp6
bash $LOBEINR_REPO/evaluation/refb/build_ref_b1000.sh $S
python $LOBEINR_REPO/data/prebuild_ref_caches.py $S
python - $S <<'PY'
import hashlib, json, os, sys, time
from pathlib import Path
S = sys.argv[1]
MP = Path(os.environ["MP"]); D = MP / "data" / S
def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()
files = ["ref/fod/wmfod.nii.gz", "ref/fod/gm.nii.gz", "ref/fod/csf.nii.gz", "ref/dti/fa.nii.gz", "ref/dti/md.nii.gz",
         "ref/wm_mask_fa02.nii.gz", "ref/mask_input_std.nii.gz", "ref/halves/wmfod_dir96.nii.gz", "ref/halves/wmfod_dir97.nii.gz",
         "ref_b1000/fod/wmfod.nii.gz"]
for T in ("sp6", "ss1000"):
    files += [f"input/{T}/dwi.nii.gz", f"input/{T}/test_dwi.nii.gz", f"input/{T}/mask.nii.gz", f"input/{T}/train_indices.txt",
              f"input/{T}/val_indices.txt", f"input/{T}/test_indices.txt", f"staged/{T}/dwmri.nii.gz", f"staged/{T}/wm.txt",
              f"staged/{T}/train_indices_{T}.txt"]
out = {"subject": S, "made": time.strftime("%F %T"),
       "preprocessing": "PreQual v1.0.8 defaults, native (hcp_topup/code/prequal_native.py): dwidenoise, prenormalize, topup on "
                        "all b0s incl. reverse-PE (RL) b0s, eddy_cuda --repol --cnr_maps --topup; no degibbs, no N4. One "
                        "leak-free chain per setting input (that setting's dir95_LR input volumes + dir95_RL b0s) and one for "
                        "the reference (dir96_LR + dir97_LR + their RL b0s).",
       "mask": "input/<T>/mask.nii.gz = dwi2mask of that input dwi only; ref mask_input_std = input/sp6 mask",
       "test_volumes": "raw dir95_LR, one cubic-spline resample through the input's topup field + interpolated rigid transform (test_align_single.py)",
       "clamp": "input dwi, test_dwi, ref dwi clamped >= 0",
       "md5": {f: md5(D / f) for f in files if (D / f).exists()}}
for k in ("ref_qc.json",):
    p = D / "ref" / k
    if p.exists():
        out[k] = json.loads(p.read_text())
(D / "PROVENANCE.json").write_text(json.dumps(out, indent=1))
print("wrote", D / "PROVENANCE.json")
PY
date '+%F %T make_data complete' > $D/.VERIFIED
