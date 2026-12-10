#!/bin/bash
# Voxel-wise MSMT-CSD baseline (CPU) on a staged setting (= methods/common/run_msmt.sh with a FIXED WM lmax):
#   multi-shell : experiments/baselines_v9/msmt_csd.py --wm-lmax L (dhollander WM/GM/CSF on b0 + train; dwi2fod msmt_csd
#                 -lmax L,0,0; predicted_full at all dirs). Main row: msmt_csd = L 8 (MRtrix default; user decision);
#                 appendix: msmt_csd_l4 = L 4. (The paper picked L from 4/6/8 by validation PSNR; not used here.)
#   single-shell: experiments/baselines_v14/p0_v14.py --vols bt (2-tissue WM + CSF on b0 + train, -lmax 8,0)
# Usage: run_msmt.sh <S> <T> [name=msmt_csd] [L=8]
set -uo pipefail
source "$(dirname "$0")/../../config.sh"; lobeinr_env
S=$1; T=$2; NAME=${3:-msmt_csd}; L=${4:-8}; D=$MP/data/$S/staged/$T; O=$MP/runs/$S/$T/$NAME; NTHR=${NTHR:-4}
[[ -f $O/predicted_full.nii.gz && -z ${FORCE:-} ]] && { echo "exists $O"; exit 0; }
NSH=$(python -c "import numpy as np; b=np.loadtxt('$D/dwmri.bval'); print(len(set(np.round(b[b>=50]/1000))))")
t0=$(date +%s)
if [[ $NSH == 1 ]]; then
  python $LOBEINR_REPO/methods/baselines/msmt_csd/p0_v14.py --data-dir $D --tag $T --out $O --vols bt --nthreads $NTHR; rc=$?; L=8
else
  python $LOBEINR_REPO/methods/baselines/msmt_csd/msmt_csd.py --subject $D --tag $T --out $O --wm-lmax $L --nthreads $NTHR; rc=$?
fi
echo "{\"method\": \"msmt_csd\", \"name\": \"$NAME\", \"wm_lmax\": $L, \"subject\": \"$S\", \"setting\": \"$T\", \"rc\": $rc, \"cpu_wall_seconds\": $(( $(date +%s) - t0 )), \"nthreads\": $NTHR, \"host\": \"$(hostname)\", \"finished\": \"$(date -Is)\"}" > $O/runtime.json
echo "$(date '+%F %T') $NAME $S $T L$L rc $rc" >> $MP/logs/train.log
exit $rc
