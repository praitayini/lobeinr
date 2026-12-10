#!/bin/bash
# Train + predict one of our INR variants (r2b, tw40, r2b_ss, ...) from methods/<m>/config.json.
#   env   = config "env" (+ config "settings"[<setting>] overrides) + SPLIT_TAG=<setting> SEED=<seed> + extra VAR=val args
#   code  = config "code_dir" (train_tf.py + decomp.py; default methods/lobeinr_fixed)
#   data  = data/<S>/staged/<setting>        predict = shared/needlet_v14/bridge/predict_bridge.py (unchanged)
#   out   = runs/<S>/<setting>/<m>[_s<seed>]/ (predicted_full, fod_sh, s0, fiso) + train/ (config.json, train.log,
#           checkpoints) + runtime.json.  SMOKE=1: out under smoke/, data = staged_smoke (4-slice mask, MASK=mask_smoke) for short tests with EPOCHS=1 MIN_EPOCHS=1.
# Usage: methods/lobeinr_fixed/train_ours.sh <m> <S> <setting> [seed] [VAR=val ...]
set -uo pipefail
source "$(dirname "$0")/../../config.sh"; lobeinr_env
export OMP_NUM_THREADS=4
m=$1; S=$2; T=$3; shift 3
SEED=0; if [[ $# -gt 0 && $1 != *=* ]]; then SEED=$1; shift; fi
MD=$LOBEINR_REPO/methods/lobeinr_fixed/configs/$m; CFG=$MD/config.json
name=$m; [[ $SEED != 0 ]] && name=${m}_s$SEED
ROOTD=$MP/runs; [[ -n ${SMOKE:-} ]] && ROOTD=$MP/smoke
DATA=$MP/data/$S/staged/$T
if [[ -n ${SMOKE:-} ]]; then python $MP/methods/common/smoke_data.py $S $T > /dev/null; DATA=$MP/data/$S/staged_smoke/$T; set -- MASK=mask_smoke "$@"; fi
RUN=$ROOTD/$S/$T/$name; W=$RUN/train
read -r CODE ENVS < <(python - $CFG $T <<'PY'
import json, os, sys
c = json.load(open(sys.argv[1])); T = sys.argv[2]
e = dict(c["env"]); e.update(c.get("settings", {}).get(T, {}).get("env", {}))
print(os.environ["LOBEINR_REPO"] + "/" + c.get("code_dir", "methods/lobeinr_fixed"), " ".join(f"{k}={v}" for k, v in e.items()))
PY
)
[[ -f $RUN/predicted_full.nii.gz && -z ${FORCE:-} ]] && { echo "exists $RUN"; exit 0; }
if [[ $m == r2b_ss && -z ${SMOKE:-} ]]; then   # gradient-calibrated lobe weights per single-shell setting (ss3000: calib_r2b_ss.json; ss1000: configs/calib_r2b_ss1000.json)
  CAL=$MD/../calib_r2b_ss.json; [[ $T != ss3000 ]] && CAL=$MD/../calib_r2b_$T.json
  [[ -f $CAL ]] || { echo "r2b_ss needs $CAL"; exit 3; }
  ENVS="$ENVS $(python -c "import json; w=json.load(open('$CAL'))['lobe_weights']; print(' '.join(f'{k}={v}' for k, v in w.items()))")"
fi
[[ -d $DATA ]] || { echo "no data $DATA (run data/make_data.sh $S)"; exit 1; }
mkdir -p $W
t0=$(date +%s)
(cd $CODE && env DATA_DIR=$DATA RUN_DIR=$W SPLIT_TAG=$T $ENVS SEED=$SEED "$@" python train_tf.py > $W/train.log 2>&1); rc=$?
t1=$(date +%s)
if [[ $rc == 0 ]]; then
  (cd $V14/bridge && python predict_bridge.py --run-dir $W --data-dir $DATA --out $RUN --force > $W/predict.log 2>&1); rc=$?
fi
t2=$(date +%s)
cat > $RUN/runtime.json <<J
{"method": "$m", "name": "$name", "subject": "$S", "setting": "$T", "seed": $SEED, "rc": $rc, "train_seconds": $((t1 - t0)),
 "predict_seconds": $((t2 - t1)), "host": "$(hostname)", "finished": "$(date -Is)",
 "code_dir": "$CODE", "train_tf_md5": "$(md5sum $CODE/train_tf.py | cut -c1-32)", "env": "$ENVS SEED=$SEED $*"}
J
echo "$(date '+%F %T') $name $S $T rc $rc train $((t1 - t0))s predict $((t2 - t1))s $(grep BEST $W/train.log)" | tee -a $MP/logs/train.log
exit $rc
