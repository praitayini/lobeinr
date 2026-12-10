#!/bin/bash
# Everything after PreQual for one subject, idempotent; each step runs once its inputs exist:
#   finalize_input sp6 -> finalize_ref (aligned to input/sp6) -> make_data (layout, staging, ref_b1000, caches)
#   finalize_input ss1000 (+ ss1000-vs-sp6 b0 agreement) -> make_data again (stages ss1000)
#   hcp_sub102816 only: finalize_input spN (N = 9, 12, 18, 24, 30) -> make_data again
# Usage: post_subject.sh <id>
set -uo pipefail
ID=$1; S=hcp_sub$ID
source "$(dirname "$0")/../config.sh"
H=$HCP_ROOT
W=$H/work/$S; R=$DATA_ROOT/data_v14/$S; L=$H/logs
log() { echo "[$(date '+%F %T')] $S $*" >> $L/post.log; }
run() { local name=$1; shift; log "start $name"; if nice -n 19 "$@" > $L/${name}_$S.log 2>&1; then log "done  $name"; else log "FAILED $name (see $L/${name}_$S.log)"; return 1; fi; }
export THREADS=${THREADS:-4}

main_steps() {
  if [[ -f $W/input_sp6/.done && ! -f $R/input/sp6/test_moco.json ]]; then run finalize_input_sp6 bash $LOBEINR_REPO/preprocessing/finalize_input.sh $ID sp6 || return 1; fi
  if [[ -f $W/ref/.done && -f $R/input/sp6/test_moco.json && ! -f $R/ref/ref_qc.json ]]; then run finalize_ref bash $LOBEINR_REPO/preprocessing/finalize_ref.sh $ID sp6 || return 1; fi
  if [[ -f $R/ref/ref_qc.json && ! -f $MP/data/$S/.VERIFIED ]]; then run make_data bash $LOBEINR_REPO/data/make_data.sh $S || return 1; fi
  if [[ -f $W/input_ss1000/.done && -f $R/input/sp6/test_moco.json && ! -f $R/input/ss1000/test_moco.json ]]; then
    run finalize_input_ss1000 bash $LOBEINR_REPO/preprocessing/finalize_input.sh $ID ss1000 || return 1
  fi
  if [[ -f $R/input/ss1000/test_moco.json && -f $MP/data/$S/.VERIFIED && ! -f $MP/data/$S/staged/ss1000/csf.txt ]]; then
    run make_data_ss1000 bash $LOBEINR_REPO/data/make_data.sh $S || return 1
  fi
  local T
  for T in sp9 sp12 sp18 sp24 sp30; do
    if [[ -f $W/input_$T/.done && -f $R/input/sp6/test_moco.json && ! -f $R/input/$T/test_moco.json ]]; then
      run finalize_input_$T bash $LOBEINR_REPO/preprocessing/finalize_input.sh $ID $T || continue
    fi
    if [[ -f $R/input/$T/test_moco.json && -f $MP/data/$S/.VERIFIED && ! -f $MP/data/$S/staged/$T/csf.txt ]]; then
      run make_data_$T bash $LOBEINR_REPO/data/make_data.sh $S || true
    fi
  done
}

main_steps
exit 0
