#!/bin/bash
# calib_proto.sh <S> <T>: lobe-loss weight calibration for setting T by the paper's rule (methods/r2b_ss/calibrate.sh):
#   TW40 (R2b config, lobe weights 0) trained at T; CALIB_GRAD (mean |d data / d f|, 100 steps, first 1024 voxels,
#   LR 1e-12, paper's calibration env) at its checkpoint; ratio = g_T / g_sp6, where g_sp6 is measured the same way at
#   the subject's sp6 TW40 checkpoint (T=sp6 writes only that reference); lobe weights = R2b's (1.31e-4, 1.31e-2) x ratio.
#   T=ss1000 checks the rule on this data against the paper's ss1000 ratio 0.5127 (tw40_ss checkpoint, N_ISO=1).
# Out: $CALIB_DIR/<S>_<T>.json (lobe_weights), logs in phase2/calib/work/<S>/<T>/train.log.
set -uo pipefail
S=$1; T=$2
source "$(dirname "$0")/../../config.sh"; lobeinr_env; P=$MP/phase2
OUT=$CALIB_DIR/${S}_$T.json; [[ -f $OUT ]] && { echo "exists $OUT"; exit 0; }
NI=2; TWN=tw40; [[ $T == ss1000 ]] && { NI=1; TWN=tw40_ss; }
CK=$MP/runs/$S/$T/$TWN/train/checkpoints/best_model.pt
if [[ ! -f $CK ]]; then
  [[ $T == sp6 || $T == ss1000 ]] && { echo "missing $CK"; exit 1; }
  bash $LOBEINR_REPO/methods/lobeinr_fixed/train_ours.sh tw40 $S $T || exit 1
fi
[[ -f $CK ]] || { echo "no checkpoint $CK"; exit 1; }
CFG="RESPONSE=dhollander LEARN_R=0 CLIP=0 ENC=fourier FOURIER_SIGMA=4 FOURIER_N=5000 HIDDEN=1024 LAYERS=4 LR=1e-12 B0_FIT=1 EPOCHS=1 MIN_EPOCHS=1 ACT=silu NN_MODE=inr LAMBDA_NN=1 LAMBDA_CONT2=0 CALIB_GRAD=1 CALIB_STEPS=100 SEED=0 LOSS=mse NORM=global LOSSW=inr"
W=$P/calib/work/$S/$T; mkdir -p $W
(cd $LOBEINR_REPO/methods/lobeinr_fixed && env DATA_DIR=$MP/data/$S/staged/$T RUN_DIR=$W SPLIT_TAG=$T $CFG N_ISO=$NI INIT_CKPT=$CK python train_tf.py > $W/train.log 2>&1)
python3 - $S $T $W $CK $OUT <<'PY'
import json, os, re, socket, sys
from pathlib import Path
S, T, W, CK, OUT = sys.argv[1:]
CAL = Path(os.environ["CALIB_DIR"])
g = float(re.search(r"CALIB_GRAD mean \|d data / d f\| over \d+ steps \(first 1024 vox\): ([0-9.e+-]+)", Path(W, "train.log").read_text()).group(1))
cal = {"subject": S, "setting": T, "g_data": g, "checkpoint": CK, "log": W + "/train.log", "host": socket.gethostname(),
       "rule": "methods/r2b_ss/calibrate.sh: lobe weights = R2b (1.31e-4, 1.31e-2) x g_T / g_sp6; g = mean |d data/d f|, 100 steps, LR 1e-12"}
if T != "sp6":
    g6 = json.loads((CAL / f"{S}_sp6.json").read_text())["g_data"]
    r = g / g6
    cal.update({"g_data_sp6": g6, "ratio": r, "lobe_weights": {k: float(f"{v * r:.4g}") for k, v in {"LAMBDA_DARD": 1.31e-4, "LAMBDA_DSEP": 1.31e-2}.items()}})
    if T == "ss1000":
        cal["paper_ratio_ss1000"] = 0.5127027230896885
else:
    cal["paper_g_sp6_dev100610"] = 1.98855e-4
Path(OUT).write_text(json.dumps(cal, indent=1))
print(json.dumps(cal))
PY
