# Shared paths and tools for the LA5c extension. Source it: `. scripts/env.sh`
source "$(dirname "${BASH_SOURCE[0]}")/../../config.sh"
export L=$LA5C_ROOT   # this experiment (outputs)
export PILOT=$LA5C_PILOT   # pilot (read only)
export W=${W:-$L/work}   # output root (work = no-denoise, work_den = pilot rescore)
export LA5C=$LA5C_RAW   # raw OpenNeuro ds000030 copy (diffusion only)
export PY=$TORCH_ENV/bin/python
export PATH=$MRTRIX_BIN:$FSLDIR/share/fsl/bin:$FSLDIR/bin:$ANTS_DIR/bin:$PATH
export FSLDIR FSLOUTPUTTYPE=NIFTI_GZ ANTSPATH=$ANTS_DIR/bin
. $FSLDIR/etc/fslconf/fsl.sh 2>/dev/null || true
export T=${THREADS:-8}
export OMP_NUM_THREADS=$T ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=$T
step() { echo "[$(date '+%F %T')] $*"; }
