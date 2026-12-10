#!/bin/bash
# Step 5. LobeINR, single shell (code name r2b_ss, setting ss1000), with exactly the paper's settings:
# env from midl_paper/methods/r2b_ss/config.json + lobe weights from midl_paper/runs/calib_r2b_ss1000.json,
# code = config code_dir (train_tf.py), predict = needlet_v14/bridge/predict_bridge.py.
# Same as midl_paper/methods/common/train_ours.sh, but data and outputs live under la5c/work/ (the live MIDL tree is
# never written to). METHOD=tw40_ss runs "LobeINR - lobe layer" the same way (no calibration file).
# Usage: bash scripts/05_fit_lobeinr.sh <sub> [VAR=val ...]
set -uo pipefail
source $( dirname "$0" )/env.sh
lobeinr_env
export OMP_NUM_THREADS=4
S=${1:?sub}; shift; m=${METHOD:-r2b_ss}; TAG=ss1000
CFG=$LOBEINR_REPO/methods/lobeinr_fixed/configs/$m/config.json
DATA=$W/$S/staged/$TAG; RUN=$W/$S/runs/${RUN_NAME:-$m}; WD=$RUN/train   # la5c: RUN_NAME override
read -r CODE ENVS < <(python - $CFG $TAG <<'PY'
import json, os, sys
c = json.load(open(sys.argv[1])); T = sys.argv[2]
e = dict(c["env"]); e.update(c.get("settings", {}).get(T, {}).get("env", {}))
print(os.environ["LOBEINR_REPO"] + "/" + c.get("code_dir", "methods/lobeinr_fixed"), " ".join(f"{k}={v}" for k, v in e.items()))
PY
)
[[ -n ${CODE_DIR:-} ]] && CODE=$CODE_DIR   # la5c: patched code copy (experiments/la5c_nodenoise/code)
if [[ $m == r2b_ss ]]; then
  CAL=$LOBEINR_REPO/methods/lobeinr_fixed/configs/calib_r2b_$TAG.json
  ENVS="$ENVS $(python -c "import json; w=json.load(open('$CAL'))['lobe_weights']; print(' '.join(f'{k}={v}' for k, v in w.items()))")"
fi
[[ -f $RUN/predicted_full.nii.gz && -z ${FORCE:-} ]] && { echo "exists $RUN"; exit 0; }
[[ -d $DATA ]] || { echo "no data $DATA (run 03_stage.py $S)"; exit 1; }
mkdir -p $WD
t0=$(date +%s)
(cd $CODE && env DATA_DIR=$DATA RUN_DIR=$WD SPLIT_TAG=$TAG $ENVS SEED=0 "$@" python train_tf.py > $WD/train.log 2>&1); rc=$?
t1=$(date +%s)
[[ $rc == 0 ]] && { (cd ${CODE_DIR:-$V14/bridge} && python predict_bridge.py --run-dir $WD --data-dir $DATA --out $RUN --force > $WD/predict.log 2>&1); rc=$?; }
t2=$(date +%s)
cat > $RUN/runtime.json <<J
{"method": "$m", "subject": "$S", "setting": "$TAG", "rc": $rc, "train_seconds": $((t1 - t0)), "predict_seconds": $((t2 - t1)),
 "host": "$(hostname)", "finished": "$(date -Is)", "code_dir": "$CODE",
 "train_tf_md5": "$(md5sum $CODE/train_tf.py | cut -c1-32)", "env": "$ENVS SEED=0 $*"}
J
echo "$(date '+%F %T') $m $S rc $rc train $((t1 - t0))s predict $((t2 - t1))s" | tee -a $W/train.log
exit $rc
