#!/bin/bash
# Common 38-direction reference for the 6/12/24 sweep: 02_prep.sh ref (pilot chain, MP-PCA on) + 04 ref fits.
set -uo pipefail
cd "$(dirname "$0")/.."
. scripts/env.sh
export W=$L/dirsweep/ref38
mkdir -p $W/logs
one() {
  s=$1
  bash scripts/02_prep.sh $s ref > $W/logs/prep_${s}_ref.log 2>&1 || { echo "PREP_FAILED $s"; return; }
  MODES=ref bash scripts/04_fit_voxelwise.sh $s > $W/logs/vox_$s.log 2>&1 || echo "VOX_FAILED $s"
  echo "REF38_DONE $s"
}
export -f one
printf "%s\n" "$@" | THREADS=6 xargs -P 3 -I{} bash -c 'one {}'
echo REF38_ALL_DONE
