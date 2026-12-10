#!/bin/bash
# Per subject, P in parallel, nice 10:
#   reference chain (02 ref, MP-PCA ON as dirsweep/ref38) + reference fits (04 MODES=ref) -> full/ref38/<s>/
#   input chain (02 input, DENOISE=0) + 03 stage + 04 input fits                         -> full/n06_d0/<s>/
# 02 = ext/02_prep_t.sh (02_prep.sh with only the env line changed); 03/04 are the originals.
# Each step retried once (FORCE=1). Markers in ext/logs/cpu.status.  Usage: P=3 THREADS=5 bash cpu_pipeline_t.sh sub-...
set -uo pipefail
. "$(dirname "$0")/env_t.sh"
cpu_one() {
  s=$1; R=$F/ref38; N=$F/n06_d0; SC=$LOBEINR_REPO/la5c/scripts
  grep -q "CPU_DONE $s$" $X/logs/cpu.status 2>/dev/null && return
  mkdir -p $R/logs $N/logs $N/$s/fits
  try() { local name=$1; shift; "$@" || { echo "[$(date '+%F %T')] RETRY $s $name" >> $X/logs/cpu.status; FORCE=1 "$@"; } \
          || { echo "CPU_FAILED $s $name" >> $X/logs/cpu.status; return 1; }; }
  try prep_ref env W=$R bash $SX/02_prep_t.sh $s ref >> $R/logs/prep_${s}_ref.log 2>&1 || return
  try fit_ref env W=$R MODES=ref bash $SC/04_fit_voxelwise.sh $s >> $R/logs/vox_$s.log 2>&1 || return
  ln -sfn $F/n06/$s/splits $N/$s/splits
  ln -sfn $R/$s/ref $N/$s/ref
  ln -sfn $R/$s/fits/ref $N/$s/fits/ref
  try prep_input env W=$N DENOISE=0 bash $SX/02_prep_t.sh $s input >> $N/logs/prep_${s}_input.log 2>&1 || return
  try stage env W=$N $PY $SC/03_stage.py $s >> $N/logs/stage_$s.log 2>&1 || return
  try fit_input env W=$N bash $SC/04_fit_voxelwise.sh $s >> $N/logs/vox_$s.log 2>&1 || return
  echo "CPU_DONE $s" >> $X/logs/cpu.status
  echo "[$(date '+%F %T')] CPU_DONE $s" >> $X/logs/status.log
}
export -f cpu_one
printf "%s\n" "$@" | xargs -P ${P:-3} -I{} nice -n 10 bash -c 'cpu_one {}'
echo "CPU_ALL_DONE $(date '+%F %T')" >> $X/logs/cpu.status
