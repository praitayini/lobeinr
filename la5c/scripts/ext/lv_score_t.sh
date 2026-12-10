#!/bin/bash
# 12- / 24-direction level, scoring (after lv_gpu_t.sh): 06, 07, ref_halves38, 07c, 08 (INR=1, CTAG=_cov) on W = full/n<N>_d0.
# Usage: LEVELS="12 24" bash lv_score_t.sh sub-...
set -uo pipefail
. "$(dirname "$0")/env_t.sh"
export RUN=r2b_ss_steps; LG=$X/logs/bpdir_score; mkdir -p $LG; N="nice -n 19"
cd $LOBEINR_REPO/la5c
for n in ${LEVELS:-12}; do for s in "$@"; do
  W=$F/n${n}_d0; O=$W/$s/score
  run() { local nm=$1; shift; env W=$W "$@" > $LG/${nm}_${s}_n$n.log 2>&1 || { echo "score failed $s n$n $nm"; return 1; }; }
  [[ -f $O/metrics_$RUN.json ]] || run score06 $N $PY scripts/06_score_pilot.py --nproc 1 $s || continue
  [[ -f $O/claims_$RUN.json ]] || run claims07 $N $PY scripts/07_score_claims.py $s || continue
  [[ -f $L/ref_halves38/$s/halves.json ]] || run halves38 NT=6 $N $PY scripts/ref_halves38.py $s || continue
  [[ -f $O/claims_consensus38h_$RUN.json ]] || run cons38h $N $PY scripts/07c_claims_consensus38.py $s || continue
  [[ -f $O/groupdiff_${RUN}_cov.json ]] || run gd_cov INR=1 CTAG=_cov $N $PY scripts/08_groupdiff.py $s || continue
done; done
