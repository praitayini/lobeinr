#!/bin/bash
# Step-matched LobeINR (RUN=r2b_ss_steps). Code = code_steps/ (byte copies
# of midl_paper/methods/r2b/code + needlet_v14). Same env, EPOCHS = MIN_EPOCHS =
# 40 x 901679 / n_voxels(mask_full), nice 19. Only paths differ.  Usage: bash run_lobeinr_t.sh <sub>
set -uo pipefail
. "$(dirname "$0")/env_t.sh"
R=$LOBEINR_REPO/la5c/code_steps
source $TORCH_ENV/bin/activate
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export PYTHONPATH=$R/v14/bridge:$R/v14
ENVS="RESPONSE=dhollander N_ISO=1 LEARN_R=0 CLIP=0 LOSS=mse ENC=fourier FOURIER_SIGMA=4 FOURIER_N=5000 HIDDEN=1024 LAYERS=4 LR=3e-4 B0_FIT=1 EPOCHS=40 MIN_EPOCHS=40 ACT=silu NN_MODE=inr LAMBDA_NN=1 LAMBDA_CONT2=0 DEC_COMPILE=0 NORM=global LOSSW=inr BATCH=2048 DEC_K=3 DEC_IT=10 DEC_REF=1 DEC_START=0 LAMBDA_DARD=1.31e-4 LAMBDA_DSEP=1.31e-2 DSEP_DEG=35 DEC_VOX=1024 DEC_GRAPH=1 LAMBDA_DARD=6.716e-05 LAMBDA_DSEP=0.006716"
S=${1:?sub}
DATA=$F/n06_d0/$S/staged/ss1000; RUN=$F/n06_d0/$S/runs/r2b_ss_steps; WD=$RUN/train
[[ -f $RUN/predicted_full.nii.gz ]] && { echo "exists $S"; exit 0; }
N=$(python -c "import nibabel as nib;print(int((nib.load('$DATA/mask_full.nii.gz').get_fdata()>0).sum()))")
EP=$((40 * 901679 / N))
mkdir -p $WD
echo "$(date '+%F %T') start $S nvox $N epochs $EP" | tee -a $X/logs/status.log
t0=$(date +%s)
(cd $R/r2b && env DATA_DIR=$DATA RUN_DIR=$WD SPLIT_TAG=ss1000 $ENVS SEED=0 EPOCHS=$EP MIN_EPOCHS=$EP nice -n 19 python train_tf.py > $WD/train.log 2>&1); rc=$?
t1=$(date +%s)
[[ $rc == 0 ]] && { (cd $R/v14/bridge && nice -n 19 python predict_bridge.py --run-dir $WD --data-dir $DATA --out $RUN --force > $WD/predict.log 2>&1); rc=$?; }
t2=$(date +%s)
cat > $RUN/runtime.json <<J
{"method": "r2b_ss", "subject": "$S", "setting": "ss1000", "rc": $rc, "train_seconds": $((t1 - t0)), "predict_seconds": $((t2 - t1)),
 "host": "$(hostname)", "finished": "$(date -Is)", "code_dir": "$R/r2b (byte copy of midl_paper/methods/r2b/code)",
 "train_tf_md5": "$(md5sum $R/r2b/train_tf.py | cut -c1-32)", "n_voxels_mask_full": $N, "env": "$ENVS SEED=0 EPOCHS=$EP MIN_EPOCHS=$EP"}
J
echo "$(date '+%F %T') done $S rc $rc train $((t1 - t0))s predict $((t2 - t1))s" | tee -a $X/logs/status.log
exit $rc
