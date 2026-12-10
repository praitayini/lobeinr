#!/bin/bash
# GPU baselines on the hcp_topup data, paper configs (release methods/common/run_{nesh,nodf}.sh, methods/shorepred/run.sh,
# methods/inr_msmtcsd{,_ss}/train.sh) with the data root swapped.
#   nesh <S> sp6     nesh_run.py --shells 1000,2000,3000 on staged/sp6 (paper: b1000+b2000 here and b3000 from its ss3000
#                    fit; NeSH fits each shell independently from that shell's volumes, so this is the same model)
#   nesh <S> ss1000  nesh_run.py --shells 1000 on staged/ss1000 (deviation: ss1000 is now its own PreQual chain, not a
#                    subset of sp6, so the paper's reuse of the sp6 b1000 fit is impossible)
#   nodf <S> sp6     faithful_v1 per shell (BO lambda: n-bo 10 x 2000 epochs, slab 3; 2000 epochs; posterior) -> --assemble
#   nodf <S> ss1000  the same protocol, shell 1000 fitted on staged/ss1000 (same deviation as NeSH)
#   shorepred <S> T  released weights, inference only; skipped for its training subjects 111312, 125525
#   inr <S> sp6 | inr <S> ss1000    INR-MSMT-CSD multi-shell / single-shell (upstream code), needs runs/<S>/<T>/msmt_csd
set -uo pipefail
source "$(dirname "$0")/../../config.sh"; lobeinr_env
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
K=$1; S=$2; T=$3
VB=$VENV_BASELINES/bin/python
X=$LOBEINR_REPO/methods/baselines/nodf
D=$MP/data/$S/staged/$T
log() { echo "$(date '+%F %T') $1 $S $T rc $2 ${3:-}" | tee -a $MP/logs/train.log; }
case $K in
nesh)
  O=$MP/runs/$S/$T/nesh; [[ -f $O/predicted_full.nii.gz ]] && { echo exists; exit 0; }
  SH=1000,2000,3000; [[ $T == ss1000 ]] && SH=1000
  mkdir -p $O; t0=$(date +%s)
  $VB $LOBEINR_REPO/methods/baselines/nesh/nesh_run.py --data-dir $D --split $T --out $O --shells $SH > $O/nesh.log 2>&1; rc=$?
  echo "{\"method\": \"nesh\", \"subject\": \"$S\", \"setting\": \"$T\", \"shells\": \"$SH\", \"rc\": $rc, \"wall_seconds\": $(( $(date +%s) - t0 )), \"host\": \"$(hostname)\", \"finished\": \"$(date -Is)\"}" > $O/runtime.json
  log nesh $rc "$(( $(date +%s) - t0 ))s"; exit $rc;;
nodf)
  O=$MP/runs/$S/$T/nodf; [[ -f $O/predicted_full.nii.gz ]] && { echo exists; exit 0; }
  SHS="1000 2000 3000"; [[ $T == ss1000 ]] && SHS=1000
  mkdir -p $O/shells; t0=$(date +%s); rc=0
  for s in $SHS; do
    [[ -f $O/shells/protocol_b$s.txt && -f $O/shells/b$s.npz ]] && continue
    $VB $X/nodf_run.py --data-dir $D --split $T --shell $s --out $O --select voxel --n-bo 10 --bo-epochs 2000 --bo-slab 3 \
      --epochs 2000 --readout posterior >> $O/nodf.log 2>&1 || { rc=1; echo "FAILED shell $s" >> $O/nodf.log; break; }
    echo faithful_v1 > $O/shells/protocol_b$s.txt
  done
  [[ $rc == 0 ]] && { $VB $X/nodf_run.py --data-dir $D --split $T --out $O --assemble >> $O/nodf.log 2>&1 || rc=$?; }
  echo "{\"method\": \"nodf\", \"subject\": \"$S\", \"setting\": \"$T\", \"protocol\": \"faithful_v1\", \"n_bo\": 10, \"bo_epochs\": 2000, \"bo_slab\": 3, \"shells\": \"$SHS\", \"rc\": $rc, \"gpu_wall_seconds\": $(( $(date +%s) - t0 )), \"host\": \"$(hostname)\", \"finished\": \"$(date -Is)\"}" > $O/runtime.json
  log nodf $rc "$(( $(date +%s) - t0 ))s"; exit $rc;;
shorepred)
  case $S in hcp_sub111312|hcp_sub125525) echo "skip $S: SHOREPred training subject"; exit 0;; esac
  O=$MP/runs/$S/$T/shorepred; [[ -f $O/predicted_full.nii.gz ]] && { echo exists; exit 0; }
  mkdir -p $O; python $LOBEINR_REPO/methods/baselines/shorepred/run_shorepred.py $S $T > $O/shorepred.log 2>&1; rc=$?
  log shorepred $rc; exit $rc;;
inr)
  if [[ $T == ss1000 ]]; then mode=single; name=inr_msmtcsd_ss; else mode=multi; name=inr_msmtcsd; fi
  O=$MP/runs/$S/$T/$name; [[ -f $O/predicted_full.nii.gz ]] && { echo exists; exit 0; }
  [[ -f $MP/runs/$S/$T/msmt_csd/wm.txt ]] || { echo "needs runs/$S/$T/msmt_csd"; exit 2; }
  t0=$(date +%s)
  OMP_NUM_THREADS=3 python $LOBEINR_REPO/methods/baselines/inr_msmtcsd/run_inr.py $mode --subject $S --tag $T --seed 0 --name $name; rc=$?
  mkdir -p $O
  echo "{\"method\": \"$name\", \"name\": \"$name\", \"seed\": 0, \"rc\": $rc, \"wall_seconds\": $(( $(date +%s) - t0 )), \"host\": \"$(hostname)\", \"finished\": \"$(date -Is)\"}" > $O/runtime.json
  log $name $rc "$(( $(date +%s) - t0 ))s"; exit $rc;;
*) echo "unknown $K"; exit 2;;
esac
