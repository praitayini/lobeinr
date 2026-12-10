#!/bin/bash
# 12- / 24-direction level, CPU part: input chain at each level in $LEVELS (02 input DENOISE=0 via ext/02_prep_t.sh ->
# 03 stage -> 04 input fits), W = full/n<N>_d0, reference = the subject's full/ref38 (same as its 6-dir run).
# Usage: LEVELS="12 24" P=3 THREADS=5 bash lv_cpu_t.sh sub-...
set -uo pipefail
. "$(dirname "$0")/env_t.sh"
one() {
  s=$1; n=$2; N=$F/n${n}_d0; R=$F/ref38; SC=$LOBEINR_REPO/la5c/scripts
  mkdir -p $N/logs $N/$s/fits
  ln -sfn $F/n$n/$s/splits $N/$s/splits; ln -sfn $R/$s/ref $N/$s/ref; ln -sfn $R/$s/fits/ref $N/$s/fits/ref
  env W=$N DENOISE=0 bash $SX/02_prep_t.sh $s input >> $N/logs/prep_${s}_input.log 2>&1 || return
  env W=$N $PY $SC/03_stage.py $s >> $N/logs/stage_$s.log 2>&1 || return
  env W=$N bash $SC/04_fit_voxelwise.sh $s >> $N/logs/vox_$s.log 2>&1 || return
}
export -f one
for n in ${LEVELS:-12}; do for s in "$@"; do echo "$s $n"; done; done | xargs -P ${P:-3} -L1 nice -n 10 bash -c 'one $0 $1'
