#!/bin/bash
# Step 4. Voxel-wise fits (CPU, minutes per subject).
#   input (b0 + 6 train): DTI (dwi2tensor) and 2-tissue MSMT-CSD (WM lmax 8 + CSF), as in the paper's ss1000 appendix
#   ref   (b0 + 56 test): the same two fits = the 64-direction-class reference
# fixels: fod2fixel (default threshold 0.1, the paper's readout)
# Out: work/<sub>/fits/{input,ref}/{dti,csd}/
# Usage: bash scripts/04_fit_voxelwise.sh <sub>
set -euo pipefail
. "$(dirname "$0")/env.sh"
S=${1:?sub}
for MODE in ${MODES:-input}; do   # experiment: reference fits are symlinked from the pilot
  D=$W/$S/$MODE; O=$W/$S/fits/$MODE; mkdir -p $O/dti $O/csd
  G="-fslgrad $D/dwi.bvec $D/dwi.bval"
  if [[ $MODE == input ]]; then   # train volumes only (validation volumes are for early stopping of the INRs)
    V=$($PY -c "
r=lambda f:[int(x) for x in open(f).read().replace(chr(10),',').split(',') if x.strip()]
inp=r('$D/input_indices.txt'); keep=sorted(r('$D/b0_indices.txt')+r('$D/train_indices.txt'))
print(','.join(str(inp.index(i)) for i in keep))")
    mrconvert $D/dwi.nii.gz $O/dwi.mif $G -coord 3 $V -quiet -force
  else
    mrconvert $D/dwi.nii.gz $O/dwi.mif $G -quiet -force
  fi
  step "$S/$MODE: DTI"
  dwi2tensor $O/dwi.mif $O/dti/tensor.mif -mask $D/mask.nii.gz -quiet -force
  tensor2metric $O/dti/tensor.mif -fa $O/dti/fa.nii.gz -adc $O/dti/md.nii.gz -vector $O/dti/v1.nii.gz \
      -mask $D/mask.nii.gz -quiet -force
  step "$S/$MODE: 2-tissue MSMT-CSD"
  dwi2response dhollander $O/dwi.mif $O/csd/wm.txt $O/csd/gm.txt $O/csd/csf.txt -mask $D/mask.nii.gz -nthreads $T -quiet -force
  dwi2fod msmt_csd $O/dwi.mif $O/csd/wm.txt $O/csd/wmfod.nii.gz $O/csd/csf.txt $O/csd/csf.nii.gz \
      -lmax 8,0 -mask $D/mask.nii.gz -nthreads $T -quiet -force
  fod2fixel $O/csd/wmfod.nii.gz $O/csd/fixels -afd afd.mif -peak_amp peak.mif -fmls_peak_value 0.1 \
      -mask $D/mask.nii.gz -nthreads $T -quiet -force
  rm -f $O/dwi.mif
done
step "$S: voxel-wise fits DONE"
