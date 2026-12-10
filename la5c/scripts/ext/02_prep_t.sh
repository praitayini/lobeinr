# EXTENSION COPY of scripts/02_prep.sh: only the env line differs.
#!/bin/bash
# Step 2. PreQual-style preprocessing, the same chain as the HCP paper (midl_paper/prequal/prep_input_v14_gpu.sh),
# applied SEPARATELY to the input volumes and to the reference volumes, so nothing from one leaks into the other.
#   input: b0 + 6 train + 2 val   (9 volumes)  -> work/<sub>/input/
#   ref:   b0 + 56 test                  (57 volumes) -> work/<sub>/ref/
# Chain: extract -> MP-PCA dwidenoise (noise map always) -> mrdegibbs -> eddy_cuda --repol (no topup: LA5c has no
# reverse phase-encoded b0) -> eddy_quad -> clamp >= 0 -> N4 (dwibiascorrect ants) -> clamp -> mean b0 -> bet mask -> sigma
# Env: DENOISE=1|0 (default 1), EDDY_EXTRA="..." (extra eddy flags), THREADS
# Usage: bash scripts/02_prep.sh <sub> <input|ref>
set -euo pipefail
. "$(dirname "$0")/env_t.sh"
S=${1:?sub}; MODE=${2:?input|ref}
RAW=$LA5C/$S/dwi/${S}_dwi
SPL=$W/$S/splits
O=$W/$S/$MODE; WK=$O/work; E=$WK/eddy
[[ -f $O/dwi.nii.gz && -z ${FORCE:-} ]] && { step "$S/$MODE exists"; exit 0; }
mkdir -p $E
IDX=$(cat $SPL/${MODE}_indices.txt)

step "$S/$MODE: extract $(echo $IDX | tr , '\n' | wc -l) volumes"
mrconvert $RAW.nii.gz $WK/in.mif -fslgrad $RAW.bvec $RAW.bval -coord 3 $IDX -datatype float32 -quiet -force
mrinfo $WK/in.mif -export_grad_fsl $WK/in.bvec $WK/in.bval -quiet -force

step "$S/$MODE: MP-PCA noise map + denoise=${DENOISE:-1}"
dwidenoise $WK/in.mif $WK/den.mif -noise $O/noise_mppca.nii.gz -nthreads $T -quiet -force
[[ ${DENOISE:-1} == 0 ]] && mv $WK/in.mif $WK/den.mif

step "$S/$MODE: mrdegibbs"
mrdegibbs $WK/den.mif $E/eddy_in.nii.gz -nthreads $T -quiet -force
cp $WK/in.bval $E/eddy_in.bval; cp $WK/in.bvec $E/eddy_in.bvec; rm -f $WK/den.mif $WK/in.mif

$PY - $E <<'PY'
import sys, nibabel as nib, numpy as np
e = sys.argv[1]; b = np.loadtxt(f"{e}/eddy_in.bval", ndmin=1); img = nib.load(f"{e}/eddy_in.nii.gz")
d = np.asarray(img.dataobj, dtype=np.float32)
nib.save(nib.Nifti1Image(d[..., b < 50].mean(-1), img.affine), f"{e}/b0_avg.nii.gz")
open(f"{e}/index.txt", "w").write(" ".join(["1"] * len(b)) + "\n")
PY
# LA5c: PhaseEncodingDirection j-, TotalReadoutTime 0.0883 s (BIDS sidecar). Without topup it only labels the PE axis.
echo "0 -1 0 0.0883" > $E/acqparams.txt
bet $E/b0_avg.nii.gz $E/bet -f 0.25 -m -n -R
mv $E/bet_mask.nii.gz $E/eddy_mask.nii.gz

if [[ ! -f $E/eddy_results.nii.gz ]]; then
  step "$S/$MODE: eddy_cuda --repol ${EDDY_EXTRA:-}"
  $FSLDIR/bin/eddy_cuda --imain=$E/eddy_in.nii.gz --bvals=$E/eddy_in.bval \
      --bvecs=$E/eddy_in.bvec --mask=$E/eddy_mask.nii.gz --acqp=$E/acqparams.txt --index=$E/index.txt --repol --cnr_maps \
      ${EDDY_EXTRA:-} --out=$E/eddy_results > $E/eddy.log 2>&1 || { step "eddy_cuda FAILED"; tail -20 $E/eddy.log; exit 3; }
fi
rm -rf $E/eddy_results.qc
eddy_quad $E/eddy_results -idx $E/index.txt -par $E/acqparams.txt -m $E/eddy_mask.nii.gz -b $E/eddy_in.bval \
    -g $E/eddy_in.bvec > $E/eddy_quad.log 2>&1 || step "eddy_quad failed (see $E/eddy_quad.log)"

step "$S/$MODE: N4"
mrcalc $E/eddy_results.nii.gz 0 -max $WK/eddy_pos.nii.gz -quiet -force
dwibiascorrect ants $WK/eddy_pos.nii.gz $WK/unb.nii.gz -fslgrad $E/eddy_results.eddy_rotated_bvecs $E/eddy_in.bval \
    -mask $E/eddy_mask.nii.gz -bias $O/bias_field.nii.gz -scratch $WK/TEMP_N4 -nthreads $T -quiet -force
rm -rf $WK/TEMP_N4 $WK/eddy_pos.nii.gz
mrcalc $WK/unb.nii.gz 0 -max $O/dwi.nii.gz -datatype float32 -quiet -force
rm -f $WK/unb.nii.gz
cp $E/eddy_in.bval $O/dwi.bval; cp $E/eddy_results.eddy_rotated_bvecs $O/dwi.bvec

step "$S/$MODE: mask + sigma"
$PY - $O <<'PY'
import sys, nibabel as nib, numpy as np
o = sys.argv[1]; b = np.loadtxt(f"{o}/dwi.bval", ndmin=1); img = nib.load(f"{o}/dwi.nii.gz")
d = np.asarray(img.dataobj, dtype=np.float32)
nib.save(nib.Nifti1Image(d[..., b < 50].mean(-1), img.affine), f"{o}/b0_mean.nii.gz")
n = nib.load(f"{o}/noise_mppca.nii.gz").get_fdata(); bf = nib.load(f"{o}/bias_field.nii.gz").get_fdata()
s = np.where(bf > 0, n / np.maximum(bf, 1e-6), 0)
nib.save(nib.Nifti1Image(np.nan_to_num(s).astype(np.float32), img.affine), f"{o}/sigma.nii.gz")
PY
bet $O/b0_mean.nii.gz $WK/bet -f 0.25 -m -n -R
mv $WK/bet_mask.nii.gz $O/mask.nii.gz
cp $SPL/*_indices.txt $O/
step "$S/$MODE: DONE"
