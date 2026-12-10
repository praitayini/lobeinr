#!/bin/bash
# PreQual'd reference chain -> data_v14-layout ref dir, following prep_ref_v14.sh after its eddy/N4 step:
#   dir96_LR + dir97_LR volumes of PREPROCESSED (RL b0s dropped; dir96 first, 193 vols, eddy-rotated bvecs, raw bvals)
#   -> rigid 6 dof (flirt normmi, +-10 deg search, refweight = input mask) of the ref mean b0 to the input/<tag> mean b0
#   -> one sinc mrtransform (gradients rotated) -> clamp >= 0; mask_input_std = input/<tag> mask (the paper used input/std;
#   the new-subject protocol and this rerun use the preprocessed split); sigma_native_scale = RMS of the per-run MP-PCA
#   noise maps (dir97 x its prenormalization gain), no N4 division (no N4 in PreQual defaults).
# mask_input_std = input/sp6 mask (dwi2mask of the sp6 input only). work/align_qc.json: ref<->input b0 agreement.
# Then build_ref_v14.py (data root redirected): msmt dti shfit halves qc.   Usage: finalize_ref.sh <id> [tag=sp6]
set -euo pipefail
ID=${1:?id}; TAG=${2:-sp6}; S=hcp_sub$ID
source "$(dirname "$0")/../config.sh"
H=$HCP_ROOT
source $LOBEINR_REPO/preprocessing/env_tools.sh
T=${THREADS:-8}
Q=$H/work/$S/ref/OUT; R=$DATA_ROOT/data_v14/$S/ref; W=$R/work; TGT=$DATA_ROOT/data_v14/$S/input/$TAG
RI=$H/work/$S/ref/INPUTS
[[ -f $H/work/$S/ref/.done && -f $TGT/test_moco.json ]] || { echo "ref chain or input/$TAG of $S not ready"; exit 2; }
mkdir -p $W
python - $Q $RI $W <<'PY'
import sys, json, nibabel as nib, numpy as np
q, ri, w = sys.argv[1:]
parts, bv, bc = [], [], []
for r in ("dir96_LR", "dir97_LR"):
    img = nib.load(f"{q}/PREPROCESSED/split/{r}.nii.gz")
    parts.append(np.asarray(img.dataobj, dtype=np.float32))
    bq, braw = np.loadtxt(f"{q}/PREPROCESSED/split/{r}.bval"), np.loadtxt(f"{ri}/{r}.bval")
    assert np.array_equal(bq == 0, braw < 50)
    bv.append(braw)
    bc.append(np.loadtxt(f"{q}/PREPROCESSED/split/{r}.bvec"))
a = np.concatenate(parts, -1)
nib.save(nib.Nifti1Image(a, img.affine), f"{w}/ref_cat.nii.gz")
np.savetxt(f"{w}/ref_cat.bval", np.concatenate(bv)[None], fmt="%g")
np.savetxt(f"{w}/ref_cat.bvec", np.concatenate(bc, 1), fmt="%.8f")
g = json.load(open(f"{q}/prequal_qc.json"))["gains"]
json.dump({"n96": len(bv[0]), "n97": len(bv[1]), "dir97_gain": g["dir97_LR"], "gains_prequal": g,
           "note": "PreQual prenormalization (histogram intersection of mean b0 in bet mask), relative to dir96_LR"},
          open(f"{w}/prenorm.json", "w"), indent=1)
print("ref", a.shape, "negative fraction", round(float((a < 0).mean()), 5), "gains", g)
PY
mrconvert $W/ref_cat.nii.gz $W/unb.mif -fslgrad $W/ref_cat.bvec $W/ref_cat.bval -quiet -force
rm -f $W/ref_cat.nii.gz
dwiextract $W/unb.mif - -bzero -quiet | mrmath - mean $W/b0_ref.nii.gz -axis 3 -quiet -force
flirt -in $W/b0_ref.nii.gz -ref $TGT/b0_mean.nii.gz -refweight $TGT/mask.nii.gz -dof 6 -cost normmi \
    -searchrx -10 10 -searchry -10 10 -searchrz -10 10 -omat $W/ref2tgt_flirt.mat
transformconvert $W/ref2tgt_flirt.mat $W/b0_ref.nii.gz $TGT/b0_mean.nii.gz flirt_import $W/ref2tgt_mrtrix.txt -quiet -force
mrtransform $W/unb.mif $W/aligned.mif -linear $W/ref2tgt_mrtrix.txt -template $TGT/b0_mean.nii.gz -interp sinc \
    -nthreads $T -quiet -force
mrinfo $W/aligned.mif -export_grad_fsl $R/dwi.bvec $R/dwi.bval -export_grad_mrtrix $R/dwi.b -quiet -force
mrcalc $W/aligned.mif 0 -max $R/dwi.nii.gz -datatype float32 -quiet -force
rm -f $W/aligned.mif $W/unb.mif
python - $Q $W <<'PY'
import sys, json, nibabel as nib, numpy as np
q, w = sys.argv[1:]
g = json.load(open(f"{w}/prenorm.json"))["dir97_gain"]
n = [nib.load(f"{q}/DENOISED/dir9{d}_LR_noise.nii.gz") for d in (6, 7)]
s = np.sqrt((n[0].get_fdata() ** 2 + (g * n[1].get_fdata()) ** 2) / 2)
nib.save(nib.Nifti1Image(np.nan_to_num(s).astype(np.float32), n[0].affine), f"{w}/sigma_native.nii.gz")
PY
mrtransform $W/sigma_native.nii.gz $R/sigma_native_scale.nii.gz -linear $W/ref2tgt_mrtrix.txt \
    -template $TGT/b0_mean.nii.gz -interp linear -quiet -force
dwiextract $R/dwi.nii.gz -fslgrad $R/dwi.bvec $R/dwi.bval - -bzero -quiet | mrmath - mean $R/b0_mean.nii.gz -axis 3 -quiet -force
cp $TGT/mask.nii.gz $R/mask_input_std.nii.gz
python - $R $TGT $W <<'PY'
import sys, json, subprocess, nibabel as nib, numpy as np
r, t, w = sys.argv[1:]
a = np.asarray(nib.load(f"{r}/b0_mean.nii.gz").dataobj, np.float32); b = np.asarray(nib.load(f"{t}/b0_mean.nii.gz").dataobj, np.float32)
m = nib.load(f"{t}/mask.nii.gz").get_fdata() > 0
# residual: re-register the aligned ref b0 to the input b0; RMS displacement (80 mm sphere) of that residual transform
subprocess.run(["flirt", "-in", f"{r}/b0_mean.nii.gz", "-ref", f"{t}/b0_mean.nii.gz", "-refweight", f"{t}/mask.nii.gz", "-dof", "6",
                "-cost", "normmi", "-nosearch", "-omat", f"{w}/residual.mat"], check=True)
np.savetxt(f"{w}/identity.mat", np.eye(4), fmt="%g")
res = float(subprocess.run(["rmsdiff", f"{w}/residual.mat", f"{w}/identity.mat", f"{t}/b0_mean.nii.gz"], check=True,
                           capture_output=True, text=True).stdout.split()[0])
q = {"ncc_b0_in_mask": float(np.corrcoef(a[m], b[m])[0, 1]), "residual_rms_mm (rmsdiff vs identity)": res}
json.dump(q, open(f"{w}/align_qc.json", "w"), indent=1); print("align", q)
PY
THREADS=$T python $LOBEINR_REPO/preprocessing/build_ref_v14.py $ID msmt dti shfit halves qc
echo "[$(date '+%F %T')] finalize_ref $S done"
