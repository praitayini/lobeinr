#!/bin/bash
# ACT prep for one subject (EXPLORATORY tracker comparison, DEVIATIONS.md), standard MRtrix / BATMAN recipe:
#   5ttgen fsl T1w_acpc_dc_restore_brain.nii.gz 5tt_nocoreg.mif -premasked   (HCP preprocessed T1: gradient-distortion and
#   bias corrected, so no N4); register the reference mean b0 (the space all tracking uses: ref FA, mask_input_std; brain-
#   masked with mask_input_std) -> T1 brain with plain 6-dof FLIRT (default cost corratio, no BBR);
#   transformconvert ... flirt_import; mrtransform 5tt_nocoreg.mif -linear diff2struct_mrtrix.txt -inverse 5tt_coreg.mif;
#   5tt2gmwmi 5tt_coreg.mif gmwmi.mif.  QC: act_qc.py numbers (logged) + overlay PNG for the visual QC (no numeric gate).
# Usage: act_prep.sh <S>
set -euo pipefail
source "$(dirname "$0")/../config.sh"; lobeinr_env
export FSLDIR=$FSL_ACT_DIR FSLOUTPUTTYPE=NIFTI_GZ   # FSL with data/{first,standard}
export PATH=$FSLDIR/share/fsl/bin:$FSLDIR/bin:$PATH
. $FSLDIR/etc/fslconf/fsl.sh 2>/dev/null || true
S=$1; NT=${TNT:-3}
T1=$HCP_ROOT/t1/$S; R=$DATA_ROOT/data_v14/$S/ref
O=$MP/phase2/act/$S; mkdir -p $O; cd $O
(cd $T1 && md5sum -c md5.txt) > md5_check.txt
[[ -f 5tt_nocoreg.mif ]] || 5ttgen fsl $T1/T1w_acpc_dc_restore_brain.nii.gz 5tt_nocoreg.mif -premasked -nthreads $NT -force -scratch $O/scratch_5ttgen
mrcalc $R/b0_mean.nii.gz $R/mask_input_std.nii.gz -mult b0_brain.nii.gz -force -quiet
flirt -in b0_brain.nii.gz -ref $T1/T1w_acpc_dc_restore_brain.nii.gz -dof 6 -omat diff2struct_fsl.mat
transformconvert diff2struct_fsl.mat b0_brain.nii.gz $T1/T1w_acpc_dc_restore_brain.nii.gz flirt_import diff2struct_mrtrix.txt -force -quiet
mrtransform 5tt_nocoreg.mif -linear diff2struct_mrtrix.txt -inverse 5tt_coreg.mif -force -quiet
5tt2gmwmi 5tt_coreg.mif gmwmi.mif -force -quiet -nthreads $NT
mrgrid 5tt_coreg.mif regrid -template $R/wm_mask_fa02.nii.gz 5tt_on_ref.nii.gz -interp linear -force -quiet
mrgrid gmwmi.mif regrid -template $R/wm_mask_fa02.nii.gz gmwmi_on_ref.nii.gz -interp linear -force -quiet
cat > commands.txt <<CMD
5ttgen fsl $T1/T1w_acpc_dc_restore_brain.nii.gz 5tt_nocoreg.mif -premasked
mrcalc $R/b0_mean.nii.gz $R/mask_input_std.nii.gz -mult b0_brain.nii.gz
flirt -in b0_brain.nii.gz -ref $T1/T1w_acpc_dc_restore_brain.nii.gz -dof 6 -omat diff2struct_fsl.mat   (plain 6-dof, cost corratio; no BBR)
transformconvert diff2struct_fsl.mat b0_brain.nii.gz $T1/T1w_acpc_dc_restore_brain.nii.gz flirt_import diff2struct_mrtrix.txt
mrtransform 5tt_nocoreg.mif -linear diff2struct_mrtrix.txt -inverse 5tt_coreg.mif
5tt2gmwmi 5tt_coreg.mif gmwmi.mif
CMD
python3 $(dirname $0)/act_qc.py $O $R
# No numeric gate (user decision 2026-12-06): act_qc.json numbers are logged; tracking of a subject needs its VISUAL overlay
# QC (phase2/act/<S>/VISUAL_QC_PASS, written only after the user/coordinator approved the overlay).
[[ -s act_overlay.png ]] && date '+%F %T' > ACT_DONE
