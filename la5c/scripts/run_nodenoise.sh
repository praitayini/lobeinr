#!/bin/bash
# No-denoise diagnostic: input chain with DENOISE=0, then stage, voxel-wise input fits, LobeINR (r2b_ss), score.
set -uo pipefail
cd "$(dirname "$0")/.."
. scripts/env.sh
SUBS="sub-11062 sub-11090 sub-50064"
for s in $SUBS; do
  DENOISE=0 bash scripts/02_prep.sh $s input > $W/logs/prep_${s}_input.log 2>&1 || echo "PREP_FAILED $s"
  $PY scripts/03_stage.py $s > $W/logs/stage_$s.log 2>&1 || echo "STAGE_FAILED $s"
  bash scripts/04_fit_voxelwise.sh $s > $W/logs/vox_$s.log 2>&1 || echo "VOXELWISE_FAILED $s"
  bash scripts/05_fit_lobeinr.sh $s > $W/logs/lobeinr_$s.log 2>&1 || echo "LOBEINR_FAILED $s"
done
$PY scripts/06_score_pilot.py --nproc 3 $SUBS > $W/logs/score.log 2>&1 || echo SCORE_FAILED
echo NODENOISE_DONE
