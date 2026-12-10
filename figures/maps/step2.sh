#!/bin/bash
# step 2: per-window fixel / fODF extracts (torch_env), then FURY renders (tracto_packages, Mesa CPU)
set -e
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
source "$(dirname "$0")/../../config.sh"
PY=$TORCH_ENV/bin/python
TP=$TRACTO_ENV/bin/python
S=hcp_sub102816
M=msmt_csd,nesh,nodf,inr_msmtcsd,shorepred,a2ll,a2,r2b
MG=msmt_csd,nesh,nodf,inr_msmtcsd,shorepred,a2ll,a2
MZ=inr_msmtcsd,a2ll,a2
cd "$(dirname "$0")"
RC=$($PY -c "import json;c=json.load(open(\"$FIGS_WORK/work/region11_$S.json\"))[\"centre_ijk\"];print(f\"{c[0]},{c[2]}\")")
WP=$($PY -c "import json;c=json.load(open(\"$FIGS_WORK/work/region_$S.json\"))[\"worst\"][\"patch_centre_ijk\"];print(f\"{c[0]},{c[2]}\")")
echo "rule centre $RC worst patch $WP"
nice -n 19 $PY fixel2d_extract.py $S r11orig 78,85 5 $M
nice -n 19 $PY fixel2d_extract.py $S r11 $RC 5 $M
nice -n 19 $PY fixel2d_extract.py $S worst7 $WP 3 $M
REGION=region11orig_$S.json QSFX=_typical11orig nice -n 19 $PY qual_extract11.py $S $M
REGION=region11_$S.json QSFX=_typical11 nice -n 19 $PY qual_extract11.py $S $M
nice -n 19 $PY qual_extract.py $S $M worst
NORM=1 GAMMA=0.6 PX=2400 GTAG=_orig nice -n 19 $TP glyph_region.py $S 78,85 5 $MG
NORM=1 GAMMA=0.6 PX=2400 GTAG= nice -n 19 $TP glyph_region.py $S $RC 5 $MG
nice -n 19 $TP qual_render2_11.py $S typical11orig $MZ
nice -n 19 $TP qual_render2_11.py $S typical11 $MZ
nice -n 19 $TP qual_render2.py $S worst $MZ
echo STEP2DONE > $FIGS_WORK/logs/step2.done
