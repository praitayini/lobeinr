#!/bin/bash
# PreQual'd input chain -> data_v14-layout input dir root/data_v14/<S>/input/<tag>/ (prep_input_v14.sh layout):
#   dwi.{nii.gz,bval,bvec,b}  the LR scan's volumes of PREPROCESSED (RL b0s dropped), input_indices order, clamped >= 0;
#                             bvec = eddy-rotated; bval = raw HCP values with b < 50 written as 0 (as the paper data)
#   b0_mean (of the clamped dwi), mask = MRtrix dwi2mask of this input dwi only (train / predict / score mask of every
#   method), noise_mppca (dwidenoise noise of the LR scan), sigma (= noise_mppca: no N4 in PreQual defaults, nothing to
#   divide out), *_indices.txt (+ source.json for ss1000), then test_align_single.py (one resample per test volume).
#   work/mask_bet.nii.gz = the old rule (bet -f 0.25 -R on b0_mean), QC only.
# Usage: finalize_input.sh <id> <tag>
set -euo pipefail
ID=${1:?id}; TAG=${2:?tag}; S=hcp_sub$ID
source "$(dirname "$0")/../config.sh"
H=$HCP_ROOT
source $LOBEINR_REPO/preprocessing/env_tools.sh
export THREADS=${THREADS:-8}
Q=$H/work/$S/input_$TAG/OUT; O=$DATA_ROOT/data_v14/$S/input/$TAG; SPL=$SPLITS_DIR/$S/$TAG
RAW=$HCP_RAW/sub-$ID/unprocessed_3T_Diffusion/${ID}_3T_DWI_dir95_LR
[[ -f $H/work/$S/input_$TAG/.done ]] || { echo "chain input_$TAG of $S not done"; exit 2; }
mkdir -p $O/work
N=dir95_LR_$TAG
python - $Q/PREPROCESSED/split/$N $RAW $SPL/input_indices.txt $O <<'PY'
import sys, json, nibabel as nib, numpy as np
src, raw, ii, o = sys.argv[1:]
inp = [int(x) for x in open(ii).read().strip().split(",")]
img = nib.load(src + ".nii.gz")
a = np.asarray(img.dataobj, dtype=np.float32)
assert a.shape[-1] == len(inp)
neg = float((a < 0).mean())
a = np.maximum(a, 0)
nib.save(nib.Nifti1Image(a, img.affine), f"{o}/dwi.nii.gz")
bq, braw = np.loadtxt(src + ".bval"), np.loadtxt(raw + ".bval")[inp]
assert np.array_equal(bq == 0, braw < 50)
braw = np.where(braw < 50, 0, braw)   # b0 written as exactly 0 (as ref/dwi.bval and the paper data)
np.savetxt(f"{o}/dwi.bval", braw[None], fmt="%g")
np.savetxt(f"{o}/dwi.bvec", np.loadtxt(src + ".bvec"), fmt="%.8f")
nib.save(nib.Nifti1Image(a[..., braw < 50].mean(-1), img.affine), f"{o}/b0_mean.nii.gz")
json.dump({"negative_fraction_before_clamp": neg, "negative_fraction_after_clamp": float((a < 0).mean())},
          open(f"{o}/work/clamp.json", "w"), indent=1)
print("input dwi", a.shape, "negative fraction before clamp", round(neg, 5))
PY
mrinfo $O/dwi.nii.gz -fslgrad $O/dwi.bvec $O/dwi.bval -export_grad_mrtrix $O/dwi.b -quiet -force
dwi2mask $O/dwi.nii.gz -fslgrad $O/dwi.bvec $O/dwi.bval $O/work/dwi2mask.nii.gz -nthreads $THREADS -quiet -force
bet $O/b0_mean.nii.gz $O/work/bet -f 0.25 -m -n -R; mv $O/work/bet_mask.nii.gz $O/work/mask_bet.nii.gz
python - $O <<'PY'
import sys, json, nibabel as nib, numpy as np
from scipy import ndimage
o = sys.argv[1]
ref = nib.load(f"{o}/dwi.nii.gz")
m = nib.load(f"{o}/work/dwi2mask.nii.gz")
assert np.allclose(m.affine, ref.affine, atol=1e-4) and m.shape == ref.shape[:3]
mk = np.asarray(m.dataobj) > 0
nib.save(nib.Nifti1Image(mk.astype(np.uint8), ref.affine), f"{o}/mask.nii.gz")
bt = nib.load(f"{o}/work/mask_bet.nii.gz").get_fdata() > 0
lab, n = ndimage.label(mk)
vml = float(np.prod(ref.header.get_zooms()[:3])) / 1000
info = {"rule": "dwi2mask (MRtrix defaults) on this input dwi only", "dwi2mask_ml": mk.sum() * vml, "bet_ml": bt.sum() * vml,
        "dwi2mask_components": int(n), "voxels_outside_largest_component": int(mk.sum() - np.bincount(lab.ravel())[1:].max()),
        "in_bet_not_dwi2mask": int((bt & ~mk).sum()), "in_dwi2mask_not_bet": int((mk & ~bt).sum())}
json.dump(info, open(f"{o}/work/mask_qc.json", "w"), indent=1)
print("mask", info)
PY
cp $Q/DENOISED/${N}_noise.nii.gz $O/noise_mppca.nii.gz
cp $O/noise_mppca.nii.gz $O/sigma.nii.gz
cp $SPL/*_indices.txt $O/
[[ -f $SPL/source.json ]] && python - $SPL/source.json $O/source.json $DATA_ROOT/data_v14/$S/input/sp6 <<'PY'
import sys, json
d = json.load(open(sys.argv[1]))
d["from"] = "own leak-free PreQual chain (dir95_LR input volumes of this setting + dir95_RL b0s); split = paper " + d["from"]
json.dump(d, open(sys.argv[2], "w"), indent=1)
PY
python $LOBEINR_REPO/preprocessing/test_align_single.py $RAW $Q $O
echo "[$(date '+%F %T')] finalize_input $S $TAG done"
