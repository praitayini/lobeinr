# source me: native ARM FSL / MRtrix3 / ANTs + torch_env python (paths from config.sh)
export FSLDIR FSLOUTPUTTYPE=NIFTI_GZ ANTSPATH=$ANTS_DIR/bin
export PATH=$MRTRIX_BIN:$ANTS_DIR/bin:$FSLDIR/share/fsl/bin:$FSLDIR/bin:$TORCH_ENV/bin:$PATH
export LD_LIBRARY_PATH=$ANTS_DIR/lib:${LD_LIBRARY_PATH:-}
source $TORCH_ENV/bin/activate
. $FSLDIR/etc/fslconf/fsl.sh 2>/dev/null || true
export FSLOUTPUTTYPE=NIFTI_GZ
