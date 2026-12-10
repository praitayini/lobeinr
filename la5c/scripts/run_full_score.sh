#!/bin/bash
# Full-cohort scoring on CPU, nice 19, one subject at a time, in the order given.
#   pilot subjects (already scored with RUN=r2b_ss_steps in dirsweep/n06_d0): ref_halves38 -> 07c -> 08 (INR=1, CTAG=_cov)
#   new subjects: 06 -> 07 -> ref_halves38 -> 07c -> 08 (INR=1, CTAG=_cov)
# Each step retried once. Status lines in full/score.status: SCORED <s> / SCORE_FAILED <s> <step>.
# At the end: 08 over all subjects (covariate summary) and 11_full_cohort.py.
set -uo pipefail
cd "$(dirname "$0")/.."
. scripts/env.sh
export W=$L/full/n06_d0 RUN=r2b_ss_steps PYTHONDONTWRITEBYTECODE=1
N="nice -n 19"
LOG=$L/full/logs; ST=$L/full/score.status
mkdir -p $LOG
try() { local nm=$1 s=$2; shift 2
  "$@" > $LOG/${nm}_$s.log 2>&1 && return 0
  echo "$(date '+%F %T') RETRY $s $nm" >> $ST
  "$@" > $LOG/${nm}_$s.retry.log 2>&1 && return 0
  echo "SCORE_FAILED $s $nm $(date '+%F %T')" >> $ST; return 1; }
one() { s=$1; O=$W/$s/score
  if [[ ! -f $O/metrics_$RUN.json ]]; then try score06 $s $N $PY scripts/06_score_pilot.py --nproc 1 $s || return; fi
  if [[ ! -f $O/claims_$RUN.json ]]; then try claims07 $s $N $PY scripts/07_score_claims.py $s || return; fi
  if [[ ! -f $L/ref_halves38/$s/halves.json ]]; then try halves38 $s env NT=6 $N $PY scripts/ref_halves38.py $s || return; fi
  if [[ ! -f $O/claims_consensus38h_$RUN.json ]]; then try cons38h $s $N $PY scripts/07c_claims_consensus38.py $s || return; fi
  if [[ ! -f $O/groupdiff_${RUN}_cov.json ]]; then try gd_cov $s env INR=1 CTAG=_cov $N $PY scripts/08_groupdiff.py $s || return; fi
  echo "SCORED $s $(date '+%F %T')" >> $ST
}
for s in "$@"; do
  grep -qE "^(SCORED|SCORE_FAILED) $s " $ST 2>/dev/null && continue
  one $s
done
ok=$(grep "^SCORED " $ST | awk '{print $2}' | tr '\n' ' ')
INR=1 CTAG=_cov $N $PY scripts/08_groupdiff.py $ok > $LOG/gd_cov_all.log 2>&1 || echo "SCORE_FAILED all gd_cov_all" >> $ST
[[ -f scripts/11_full_cohort.py ]] && { $N $PY scripts/11_full_cohort.py > $LOG/11_full_cohort.log 2>&1 || echo "SCORE_FAILED all 11" >> $ST; }
echo "SCORE_ALL_DONE $(date '+%F %T')" >> $ST
