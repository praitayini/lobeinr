#!/bin/bash
# train_lsn.sh <S> <T> <arm>: learned-shell-noise arms on the hcp_topup data (= ~/heldout_lsn/code/train_run.sh, data root swapped).
#   arm a2   = paper LobeINR config of setting T + lsnfr flags; a2ll = the same with the lobe layer off (tw40 / tw40_ss env)
#   sp6 a2 = methods/r2b env; sp6 a2ll = methods/tw40 env; ss1000 a2 = methods/r2b_ss env + the paper's ss1000 lobe-weight
#   calibration (LAMBDA_DARD=6.716e-05 LAMBDA_DSEP=0.006716); ss1000 a2ll = methods/tw40_ss env.
#   sp9..sp30 a2 (protocol plot) = methods/r2b env + the lobe weights calibrated for that setting (phase2/calib/<S>_<T>.json).
# Code: methods/a2/code (byte copy of heldout_lsn code/train_dg, train_tf md5 70b22282). Out: runs/<S>/<T>/<arm>/
set -uo pipefail
S=$1; T=$2; ARM=$3; SEED=0
source "$(dirname "$0")/../../config.sh"
source $TORCH_ENV/bin/activate
export PATH=$MRTRIX_BIN:$PATH PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
LSN="TARGET=raw RAW_SCALE=global REG_KEEP=1 PRED_CLIP=1 LOSS_SHELL=lsnfull"
case $T-$ARM in
  sp6-a2)      CFG=r2b;     X="";;
  sp6-a2ll)    CFG=tw40;    X="";;
  ss1000-a2)   CFG=r2b_ss;  X="LAMBDA_DARD=6.716e-05 LAMBDA_DSEP=0.006716";;
  ss1000-a2ll) CFG=tw40_ss; X="";;
  sp9-a2|sp12-a2|sp18-a2|sp24-a2|sp30-a2)   # protocol plot (102816): sp6 recipe + lobe weights calibrated for T (code/calib_proto.sh)
    CAL=$CALIB_DIR/${S}_$T.json; [[ -f $CAL ]] || { echo "needs $CAL"; exit 3; }
    CFG=r2b; X=$(python -c "import json; w=json.load(open('$CAL'))['lobe_weights']; print(' '.join(f'{k}={v}' for k, v in w.items()))");;
  *) echo "bad $T $ARM"; exit 1;;
esac
CF=$LOBEINR_REPO/methods/lobeinr_fixed/configs/$CFG/config.json
C=$LOBEINR_REPO/methods/lobeinr
D=$MP/data/$S/staged/$T
RUN=$MP/runs/$S/$T/$ARM; W=$RUN/train
[[ -f $RUN/predicted_full.nii.gz ]] && { echo "exists $RUN"; exit 0; }
[[ -f $D/dwmri.nii.gz ]] || { echo "no data $D"; exit 1; }
mkdir -p $W $MP/logs
ENVS=$(python -c "import json; e=json.load(open('$CF'))['env']; print(' '.join(f'{k}={v}' for k,v in e.items()))")
echo "$ENVS $X $LSN SEED=$SEED" > $W/run_env.txt
t0=$(date +%s)
(cd $C && env DATA_DIR=$D RUN_DIR=$W SPLIT_TAG=$T $ENVS $X $LSN SEED=$SEED nice -n 19 python train_tf.py > $W/train.log 2>&1); rc=$?
t1=$(date +%s)
if [[ $rc == 0 ]]; then
  (cd $C && nice -n 19 python predict_dg.py --run-dir $W --data-dir $D --out $RUN --force > $W/predict.log 2>&1); rc=$?
fi
t2=$(date +%s)
echo "{\"subject\": \"$S\", \"setting\": \"$T\", \"arm\": \"$ARM\", \"base\": \"$CF\", \"extra\": \"$X $LSN\", \"seed\": $SEED, \"rc\": $rc, \"train_s\": $((t1 - t0)), \"predict_s\": $((t2 - t1)), \"host\": \"$(hostname)\", \"finished\": \"$(date -Is)\", \"train_tf_md5\": \"$(md5sum $C/train_tf.py | cut -c1-32)\"}" > $RUN/runtime.json
echo "$(date '+%F %T') $ARM $S $T rc $rc train $((t1 - t0))s predict $((t2 - t1))s" | tee -a $MP/logs/train.log
exit $rc
