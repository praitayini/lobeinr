#!/bin/bash
# FINAL TRACKING PROTOCOL ("final_act2m"; user-approved 2026-12-06; supersedes iFOD2 500k protocol v2):
#   tckgen <fod> tracks.tck -algorithm iFOD2 -act act/<S>/5tt_coreg.mif -backtrack -seed_gmwmi act/<S>/gmwmi.mif
#          -select 2000000 -minlength 40 -maxlength 250   (no -cutoff / -angle: MRtrix defaults, cutoff 0.1 x 0.5 = 0.05 with
#          ACT, angle 45 deg for iFOD2; no -mask), MRTRIX_RNG_SEED 20261110, one tractogram per fODF.
#   fod: method = eval/work/<S>/<T>/<M>/fod_tracking.nii (refit scaled to the reference median l0, as every tracker);
#        reference = ref/fod/wmfod.nii.gz, tracked with the same command.
#   scoring: tractography/score_tracks.py vs the reference tracked with the same command (per-bundle TDI Dice on the 72 NEW
#   reference TractSeg bundles, focus mean, wrong-route, off-mask, length, turn60); FBC 1 draw (n 20000, seed 20261121,
#   threshold 0.125, ref mask_input_std); TractSeg bundle segmentation Dice of the refit peaks (as protocol v2).
#   -> results/<S>/<T>/<M>/tracto_final.json. Citations: Hendriks 2025 (iFOD2, GMWMI, 2M), Smith 2012 (ACT, backtracking),
#   Wasserthal 2018 + Yu 2024 (40-250 mm), MRtrix3 defaults.
# Stages: tsref <S> (reference TractSeg with endings, if missing) | ref <S> | run <S> <T> <M> (tckgen, score, TractSeg; FBC
#   deferred, user decision) | fbc <S> <T> <M> (the 1 FBC draw, after every tractogram of every subject is tracked and scored)
set -uo pipefail
source "$(dirname "$0")/../config.sh"; lobeinr_env
export CUDA_VISIBLE_DEVICES=
P=$MP/phase2; C=$LOBEINR_REPO/tractography; ST=$1; S=$2; T=${3:-sp6}; M=${4:-reference}; NT=${TNT:-3}
R=$DATA_ROOT/data_v14/$S/ref; A=$P/act/$S; N=2000000
if [[ $ST == tsref ]]; then
  TS=$MP/tracto/work/tractseg/$S/reference
  [[ -d $TS/endings_segmentations ]] && exit 0
  NT=$NT python $C/tractseg_p2.py --layout v14 --subject $S --tag sp6 --reference --endings --cpu \
    --data-dir $MP/data/$S/input/sp6 --ref-dir $R --mask $R/mask_input_std.nii.gz --out-root $MP/tracto/work || exit 1
  [[ -d $TS/endings_segmentations ]] || exit 1; exit 0
fi
[[ -f $A/ACT_DONE ]] || { echo "ACT prep missing / failed QC for $S"; exit 1; }
if [[ $ST == ref ]]; then FOD=$R/fod/wmfod.nii.gz; O=$MP/tracto/work_final/$S/reference
else FOD=$MP/eval/work/$S/$T/$M/fod_tracking.nii; O=$MP/tracto/work_final/$S/$T/$M; fi
[[ -f $FOD ]] || { echo "missing $FOD"; exit 1; }
mkdir -p $O; t=$O/tracks.tck
CMD="tckgen $FOD $t.tmp.tck -algorithm iFOD2 -act $A/5tt_coreg.mif -backtrack -seed_gmwmi $A/gmwmi.mif -select $N -minlength 40 -maxlength 250 -nthreads $NT -quiet -force"
if [[ ! -s $t ]]; then
  (( $(df --output=avail -B1G $MP | tail -1) < 100 )) && { echo "disk free < 100 GB: not tracking"; exit 4; }
  echo "df before: $(df -h --output=avail $MP | tail -1)" >> $O/timing.txt
  echo "MRTRIX_RNG_SEED=20261110 $CMD" > $O/command.txt; t0=$(date +%s)
  MRTRIX_RNG_SEED=20261110 $CMD && mv $t.tmp.tck $t || exit 1
  echo "tckgen $(( $(date +%s) - t0 ))s" >> $O/timing.txt
fi
[[ $ST == ref ]] && { date '+%F %T' > $O/REF_DONE; exit 0; }
RT=$MP/tracto/work_final/$S/reference/tracks.tck
[[ -f $MP/tracto/work_final/$S/reference/REF_DONE ]] || { echo "final reference missing"; exit 1; }
if [[ ! -f $O/score/r0.json ]]; then t0=$(date +%s); python $C/score_tracks.py $S $RT $O/score r0=$t || exit 1; echo "score $(( $(date +%s) - t0 ))s" >> $O/timing.txt; fi
if [[ $ST == fbc && ! -s $O/fbc/fbc_seed20261121.json ]]; then
  mkdir -p $O/fbc; t0=$(date +%s)
  NT=$NT python $C/fbc.py $t $R/mask_input_std.nii.gz --out $O/fbc/fbc_seed20261121.json --seed 20261121 || exit 1
  echo "fbc $(( $(date +%s) - t0 ))s" >> $O/timing.txt
fi
W=$MP/eval/work/$S/$T/$M; PRAW=$MP/runs/$S/$T/$M; [[ -d $W/pred_raw ]] && PRAW=$W/pred_raw
if [[ ! -f $MP/tracto/work/tractseg/$S/$T/$M/tract_metrics.json ]]; then
  NT=$NT python $C/tractseg_p2.py --layout v14 --subject $S --tag $T --data-dir $MP/data/$S/input/$T --mask $R/mask_input_std.nii.gz \
    --ref-dir $R --name $M --fod $W/refit_brain/fod.nii.gz:tournier07 --pred-dir $PRAW --ref-tract-dir $MP/tracto/work/tractseg/$S/reference \
    --out-root $MP/tracto/work --cpu || exit 1
fi
python - $S $T $M $O <<'PY'
import json, os, sys
from pathlib import Path
import numpy as np
S, T, M, O = sys.argv[1], sys.argv[2], sys.argv[3], Path(sys.argv[4])
MP = Path(os.environ["MP"])
FOCUS = ["CST_left", "CST_right", "CC", "SLF_I_left", "SLF_II_left", "SLF_III_left", "AF_left", "SLF_I_right", "SLF_II_right", "SLF_III_right", "AF_right"]
d = json.loads((O / "score/r0.json").read_text())
ref = json.loads((O / "score/_reference.json").read_text())
s = dict(d["summary"])
s["slf_af_cand"] = int(sum(v["n_cand"] for k, v in d["per_bundle"].items() if k.startswith(("SLF", "AF"))))
per = {b: v["tdi_dice"] for b, v in d["per_bundle"].items() if "tdi_dice" in v}
rn = {b: v["n_assigned"] for b, v in ref["per_bundle"].items()}
fp = O / "fbc/fbc_seed20261121.json"
fb = json.loads(fp.read_text()) if fp.exists() else None
tm = MP / "tracto/work/tractseg" / S / T / M / "tract_metrics.json"
ts = None
if tm.exists():
    t = json.loads(tm.read_text())
    dice = {b: float(x) for b, x in t.get("dice", {}).items() if x is not None}
    ts = {"dice_per_bundle": dice, "dice_mean": float(np.mean(list(dice.values()))) if dice else None,
          "dice_focus_mean": float(np.mean([dice[b] for b in FOCUS if b in dice])) if dice else None}
res = {"subject": S, "setting": T, "method": M, "protocol": "final_act2m: iFOD2 + ACT (5ttgen fsl, backtrack) + GMWMI seeding, 2M, 40-250 mm, MRtrix default cutoff/angle, 1 tractogram; FBC 1 draw",
       "command": (O / "command.txt").read_text().strip(), "mean": s, "tdi_dice_per_bundle": per,
       "focus_dice_per_bundle": {b: per.get(b) for b in FOCUS}, "n_assigned_per_bundle": {b: v["n_assigned"] for b, v in d["per_bundle"].items()},
       "reference_n_assigned": {"min": int(min(rn.values())), "median": float(np.median(list(rn.values()))), "per_bundle": rn},
       "fbc": {"mean": fb.get("frac_spurious"), "seed": 20261121, "n_sampled": fb.get("n_sampled"), "threshold": fb.get("threshold")} if fb else "deferred (runs after all tractograms are tracked and scored)",
       "tractseg": ts, "timing": (O / "timing.txt").read_text()}
(MP / "results" / S / T / M / "tracto_final.json").write_text(json.dumps(res, indent=1))
print(S, T, M, "final all Dice %.4f focus %.4f FBC %s" % (s.get("all_dice", float("nan")), s.get("focus_dice", float("nan")), fb.get("frac_spurious") if fb else "deferred"))
PY
