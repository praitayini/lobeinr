#!/bin/bash
# train_fixiso.sh <S>: ablation arm a2_fixiso on sp6 = the sp6 A2 recipe of code/train_lsn.sh (methods/r2b env + learned
#   shell noise, seed 0, 40 epochs, last epoch, same lobe weights) + ISO_DH=1: the two isotropic compartments use FIXED
#   per-shell attenuations from dwi2response dhollander GM / CSF (b0 + training volumes inside mask_full; each response's
#   l=0 value divided by its own b0 value, i.e. 1 at b=0 like exp(-b D)) in place of exp(-b D_j) with learned D_j; f_j stay
#   learned per voxel. Trainer and predictor unchanged (methods/a2/code, train_tf md5 70b22282; ISO_DH is an existing
#   flag, default off).
# Gate only: ISO_DH=0, RUN=<dir>, GATE="SLAB=z0,z1 EPOCHS=1 MIN_EPOCHS=1 EVAL_LAST=1".
set -uo pipefail
S=$1; T=sp6; ARM=a2_fixiso; SEED=0
source "$(dirname "$0")/../../config.sh"
C=$LOBEINR_REPO/methods/lobeinr; D=$MP/data/$S/staged/$T
CF=$LOBEINR_REPO/methods/lobeinr_fixed/configs/r2b/config.json; VENV=$TORCH_ENV; MRT=$MRTRIX_BIN
LOGF=$MP/phase2/logs/fixiso_train.log; RUN=${RUN:-$MP/runs/$S/$T/$ARM}; PP=""; VROOT=$MP/phase2/fixiso_b0view
source $VENV/bin/activate
export PATH=$MRT:$PATH PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
[[ -n $PP ]] && export PYTHONPATH=$PP
LSN="TARGET=raw RAW_SCALE=global REG_KEEP=1 PRED_CLIP=1 LOSS_SHELL=lsnfull"
ISO="ISO_DH=${ISO_DH:-1}"
GATE=${GATE:-}
W=$RUN/train
[[ -f $RUN/predicted_full.nii.gz ]] && { echo "exists $RUN"; exit 0; }
[[ -f $D/dwmri.nii.gz ]] || { echo "no data $D"; exit 1; }
# Same input as the subject's A2 run: A2 runs started before the b0 relabel (phase 1 commit 2dcb429, 2026-12-05 19:18) read
# b0 = 5 (dwmri.bval.bak); MSMT-CSD / INR-MSMT-CSD responses of those subjects were estimated with b0 = 5 too. For them the
# trainer reads a view of the staged dir (symlinks) whose dwmri.bval is a copy of dwmri.bval.bak; nothing else differs.
case $S in
  hcp_sub102816|hcp_sub104416|hcp_sub105923|hcp_sub111312|hcp_sub115825)
    V=$VROOT/$S/$T
    if [[ ! -f $V/dwmri.bval ]]; then
      mkdir -p $V && for f in $D/*; do [[ $(basename $f) == dwmri.bval ]] || ln -sfn $f $V/$(basename $f); done
      cp $D/dwmri.bval.bak $V/dwmri.bval
    fi
    cmp -s $V/dwmri.bval $D/dwmri.bval.bak || { echo "b0 view bval mismatch"; exit 1; }
    D=$V;;
esac
mkdir -p $W $(dirname $LOGF)
ENVS=$(python -c "import json; e=json.load(open('$CF'))['env']; print(' '.join(f'{k}={v}' for k,v in e.items()))")
echo "$ENVS $LSN $ISO SEED=$SEED $GATE" > $W/run_env.txt
t0=$(date +%s)
(cd $C && env DATA_DIR=$D RUN_DIR=$W SPLIT_TAG=$T $ENVS $LSN $ISO SEED=$SEED $GATE nice -n 19 python train_tf.py > $W/train.log 2>&1); rc=$?
t1=$(date +%s)
if [[ $rc == 0 && -z $GATE ]]; then
  (cd $C && nice -n 19 python predict_dg.py --run-dir $W --data-dir $D --out $RUN --force > $W/predict.log 2>&1); rc=$?
fi
t2=$(date +%s)
echo "{\"subject\": \"$S\", \"setting\": \"$T\", \"arm\": \"$ARM\", \"base\": \"$CF\", \"extra\": \"$LSN $ISO $GATE\", \"seed\": $SEED, \"rc\": $rc, \"train_s\": $((t1 - t0)), \"predict_s\": $((t2 - t1)), \"host\": \"$(hostname)\", \"finished\": \"$(date -Is)\", \"train_tf_md5\": \"$(md5sum $C/train_tf.py | cut -c1-32)\", \"predict_dg_md5\": \"$(md5sum $C/predict_dg.py | cut -c1-32)\"}" > $RUN/runtime.json
echo "$(date '+%F %T') $ARM $S $T rc $rc train $((t1 - t0))s predict $((t2 - t1))s host $(hostname) $GATE" | tee -a $LOGF
exit $rc
