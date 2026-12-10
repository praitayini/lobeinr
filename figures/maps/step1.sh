#!/bin/bash
# step 1: windows (rule for A2, original forced), worst window, hotspots
set -e
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
source "$(dirname "$0")/../../config.sh"
PY=$TORCH_ENV/bin/python
S=hcp_sub102816
cd "$(dirname "$0")"
nice -n 19 $PY select_window.py $S 87 5 15 > $FIGS_WORK/logs/select_window_rule.log 2>&1
FORCE_CENTRE=78,85 nice -n 19 $PY select_window.py $S 87 5 15 > $FIGS_WORK/logs/select_window_orig.log 2>&1
nice -n 19 $PY select_worst.py $S 87 > $FIGS_WORK/logs/select_worst.log 2>&1
nice -n 19 $PY fig_maps.py > $FIGS_WORK/logs/fig_maps_hotspots.log 2>&1
echo STEP1DONE > $FIGS_WORK/logs/step1.done
