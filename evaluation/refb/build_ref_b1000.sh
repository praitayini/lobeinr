#!/bin/bash
# Reference for the single-shell setting, built from $DATA_ROOT/data_v14/<S>/ref.
# Second reference for the single-shell b=1000 setting: full-data b=0 + b=1000 (all dir96 + dir97 b1000 volumes) 2-tissue
# MSMT-CSD (dhollander, WM lmax 8 + CSF). Everything except fod/ is a symlink into the 3-shell reference data_v14/<S>/ref.
# Output: data/<S>/ref_b1000/. Idempotent. Usage: evaluation/refb/build_ref_b1000.sh <S>
set -euo pipefail
source "$(dirname "$0")/../../config.sh"; lobeinr_env
S=$1; R=$DATA_ROOT/data_v14/$S/ref; Q=$MP/data/$S/ref_b1000
[[ -s $Q/fod/wmfod.nii.gz ]] && { echo "exists $Q"; exit 0; }
mkdir -p $Q/fod
for f in $R/*; do n=$(basename $f); [[ $n == fod ]] && continue; ln -sfn $f $Q/$n; done
T=$(mktemp -d -p $Q)
V=$(python -c "import numpy as np; b=np.loadtxt(\"$R/dwi.bval\"); print(\",\".join(str(i) for i in np.where(b<1100)[0]))")
mrconvert $R/dwi.nii.gz $T/b.mif -fslgrad $R/dwi.bvec $R/dwi.bval -coord 3 $V -quiet -force
echo "volumes: $(mrinfo $T/b.mif -shell_sizes) at shells $(mrinfo $T/b.mif -shell_bvalues)" | tee $Q/fod/volumes.txt
dwi2response dhollander $T/b.mif $Q/fod/wm.txt $Q/fod/gm.txt $Q/fod/csf.txt -mask $R/mask_input_std.nii.gz -quiet -force -nthreads ${NT:-6}
dwi2fod msmt_csd $T/b.mif $Q/fod/wm.txt $Q/fod/wmfod.tmp.nii.gz $Q/fod/csf.txt $Q/fod/csf.nii.gz -lmax 8,0 -mask $R/mask_input_std.nii.gz -quiet -force -nthreads ${NT:-6}
sh2peaks $Q/fod/wmfod.tmp.nii.gz $Q/fod/peaks.nii.gz -num 3 -mask $R/mask_input_std.nii.gz -quiet -force -nthreads ${NT:-6}
mv $Q/fod/wmfod.tmp.nii.gz $Q/fod/wmfod.nii.gz
rm -rf $T; echo "done $Q"
