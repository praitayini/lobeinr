#!/bin/bash
# One leak-free PreQual chain of one subject: inputs .. topup .. eddy_cuda .. QC.
# Usage: run_chain.sh <id> <ref|input_sp6|input_ss1000|input_spN>     env THREADS (default 4)
set -euo pipefail
ID=${1:?id}; CH=${2:?chain}; S=hcp_sub$ID
source "$(dirname "$0")/../config.sh"
H=$HCP_ROOT
source $LOBEINR_REPO/preprocessing/env_tools.sh
RAW=$HCP_RAW/sub-$ID/unprocessed_3T_Diffusion
C=$H/work/$S/$CH
LOG=$H/logs/prequal_${S}_$CH.log
mkdir -p $C
[[ -f $C/.done ]] && exit 0
if [[ ! -f $C/INPUTS/config.csv ]]; then
  case $CH in
    ref) nice -n 19 python $LOBEINR_REPO/preprocessing/make_inputs.py $RAW $ID $C ref >> $LOG 2>&1 ;;
    input_*) T=${CH#input_}; nice -n 19 python $LOBEINR_REPO/preprocessing/make_inputs.py $RAW $ID $C input $T $SPLITS_DIR/$S/$T >> $LOG 2>&1 ;;
  esac
fi
export EDDY=$FSLDIR/bin/eddy_cuda
PRIO="nice -n 19"
$PRIO python $LOBEINR_REPO/preprocessing/prequal_native.py --config $C/INPUTS/config.csv --out $C/OUT --threads ${THREADS:-4} >> $LOG 2>&1
grep -q "OUT: DONE" $LOG
date '+%F %T' > $C/.done
