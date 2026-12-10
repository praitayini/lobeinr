#!/bin/bash
# 12- / 24-direction level, GPU part (after lv_cpu_t.sh): step-matched LobeINR (run_lobeinr_lv_t.sh) and INR-MSMT-CSD
# (run_inr_la5c.py) on W = full/n<N>_d0, one fit at a time.  Usage: LEVELS="12 24" bash lv_gpu_t.sh sub-...
set -uo pipefail
. "$(dirname "$0")/env_t.sh"
for n in ${LEVELS:-12}; do for s in "$@"; do
  W=$F/n${n}_d0
  W=$W bash $SX/run_lobeinr_lv_t.sh $s >> $W/logs/lobeinr_$s.log 2>&1 || echo "lobeinr failed $s n$n"
  if [[ ! -f $W/$s/runs/inr_msmtcsd_ss/predicted_full.nii.gz ]]; then
    ( cd $LOBEINR_REPO/la5c && W=$W nice -n 19 $PY scripts/run_inr_la5c.py $s >> $W/logs/inr_$s.log 2>&1 ) || echo "inr failed $s n$n"
  fi
done; done
