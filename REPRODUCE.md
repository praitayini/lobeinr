# Reproducing the paper

There are two levels:

1. **From the shipped tables (minutes, CPU).** `numbers.tex`, every table and most figures regenerate from `results/`.
2. **From raw data (days, GPU).** Preprocessing, fitting every method, scoring and tractography on HCP and LA5c.
   This also regenerates `results/`.

## Setup

```bash
source config.sh                 # set the /path/to placeholders first, or export the variables before sourcing
bash third_party/fetch.sh        # NODF, INR-MSMT-CSD, SHOREPred (+ weights), fonts; see third_party/PINS.md
mkdir -p $NUMBERS_OUT $FIG_OUT
```

Every Python script reads its paths from the environment variables in `config.sh`. Shell scripts source `config.sh`
themselves. Python versions and packages are in `environment/` (`pip_freeze_*.txt`, `TOOL_VERSIONS.md`). Use
`$TORCH_ENV/bin/python` unless a row says otherwise.

## Paper outputs

"Tables" means the output regenerates from `results/` alone. "Imaging" means it needs pipeline outputs (NIfTI
volumes, tractograms or figure intermediates) that are not in this repo.

| Output | Command | Inputs | Needs |
|---|---|---|---|
| `numbers.tex` (all result macros; also `tab:fixiso`, `tab:single1000`, `tab:la5c`, `tab:full`) | `python stats/make_numbers.py` -> `$NUMBERS_OUT/numbers.tex`, `per_subject.json` | `results/hcp/` (`results/<S>/<T>/<M>/{metrics,tracto_final}.json`, `results_refb/`, `runs/<S>/<T>/nodf/runtime.json`, `subjects.json`), `results/protocol_hcp_sub102816.json`, `results/ablation_fixiso_n10.json`, `results/la5c/ext/{ext_cohort_all,bpdir_n128_24}.json` | Tables |
| `tab:hyper` | hand-written | `methods/lobeinr_fixed/configs/r2b/config.json` (`env`), the LSN flags in `methods/lobeinr/train_lsn.sh`, the trainer defaults in `methods/lobeinr/train_tf.py`, `tractography/final_track.sh` | - |
| `fig_quant3` (Fig. 3) | `python figures/plots/fig_quant3_abs6c.py` (after `make_numbers.py`) -> `$FIG_OUT/fig_quant3_abs6c.pdf` | `results/hcp/results/<S>/sp6/*/metrics.json`, `results/hcp/subjects.json`, `$NUMBERS_OUT/{numbers.tex,per_subject.json}` | Tables |
| `fig_ablation_b` (appendix ablation) | `python figures/plots/fig_ablation_b.py` -> `$FIG_OUT/fig_ablation_b.pdf` | `results/hcp/results/<S>/sp6/{a2,a2ll,r2b,a2_fixiso,tw40}/metrics.json`, `results/figures/fig8_c2.json` (cross-check) | Tables |
| `fig_bundles_abs` (appendix bundle Dice) | `python figures/plots/fig_bundles_abs.py` -> `$FIG_OUT/fig11_abs_b.pdf` (variant b) | `results/hcp/results/<S>/sp6/*/tracto_final.json` | Tables |
| `fig_single1000_small` (appendix b=1000) | `python figures/plots/fig_single1000_small.py` -> `$FIG_OUT/fig9_small.pdf` | `results/hcp/results/<S>/ss1000/*/metrics.json` | Tables |
| `la5c_fig_main` (Fig. 5), `la5c_fig_a_claims` (appendix) | `L=$MIDL_LA5C python la5c/figs_paper/make_figs.py` -> `$FIG_OUT/{fig_main,fig_a_claims}.pdf` | `results/la5c/` (`full_cohort_subjects.tsv`, `full/n06_d0/<sub>/score/*.json`, `ref_halves38/<sub>/halves.json`, `ext/ext_cohort_tier1.json`) | Tables |
| `fig_protocol` (appendix, more directions) | `python figures/protocol/protocol_plot_v2.py results/protocol_hcp_sub102816.json <outdir>` -> `C2_protocol_appendix.pdf` | `results/protocol_hcp_sub102816.json` | Tables (made with the Mac Python in `TOOL_VERSIONS.md`) |
| `protocol_hcp_sub102816.json` | `T=<scratch>; mkdir -p $T/phase2/results; ln -s $MIDL_MP/results $T/results; MP=$T python stats/protocol_table.py` -> `$T/phase2/results/` | `results/hcp/results/hcp_sub102816/sp{6,9,12,18,24,30}/{msmt_csd,msmt_csd_l4,a2,inr_msmtcsd,r2b}/metrics.json`, `methods/lobeinr/calib/*.json` | Tables |
| `ablation_fixiso_n10.json` | `python stats/ablation_fixiso.py` -> `$MP/phase2/results/` | `results/<S>/sp6/{a2,a2_fixiso,inr_msmtcsd}/metrics.json` and `runs/<S>/sp6/{a2,a2_fixiso}/train/checkpoints/best_model.pt` | Imaging (checkpoints). The learned D1 / D2 it reads from the checkpoints are shipped in `results/fixiso_diffusivities_n10.json` (identical to its `diffusivities` block) |
| `fig_qual8_hcp_sub102816_11` (Fig. 4) | `cd figures/maps; bash step1.sh; bash step2.sh; FSV=7.2 HREG=5 REGION=region11orig_hcp_sub102816.json ZTAG=r11orig GTAG=_orig OUTDIR=$FIGS_WORK/out_nonodf/order python fig_qual8_noLL_v2.py` | DTI maps, references, signal mask (`$MP/eval/work/...`), step 1-2 intermediates in `$FIGS_WORK/work` (FURY glyph renders: `$TRACTO_ENV`) | Imaging |
| `fig_maps_merged` (appendix maps) | `cd figures/maps; FSV=7.5 OUTDIR=$FIGS_WORK/out_nonodf/order7 python fig_maps_v2.py --voxel 78,87,85 --half 5`; `FSV=7.5 REGION=region11orig_hcp_sub102816.json QSFX=_typical11orig ZTAG=r11orig python fig_maps_merged_bottom_v2.py`; `python merge_maps_v2.py <top>.pdf <bottom>.pdf fig_maps_merged.pdf` (PyMuPDF) | staged data, `runs/<S>/sp6/<M>/predicted_full.nii.gz`, DTI maps, step 1-2 intermediates | Imaging |
| `fig_tracts3_a2_hcp_sub102816` (appendix tracts) | `python figures/plots/fig_tracts3_nonodf.py` -> `$FIG_OUT/fig_tracts3_a2_hcp_sub102816.pdf` | `$MP/tracto/work_final/hcp_sub102816/{reference,sp6/<M>}/tracks.tck`, TractSeg reference bundles, `$DATA_ROOT/data_v14/hcp_sub102816/ref/{mask_input_std,wm_mask_fa02}.nii.gz` | Imaging |
| `figure1_ms` (Fig. 1) | `cd figures/diagrams; python build_figures_ms_mockF_n10.py F; python render_chrome.py <outdir> figure1_mockF_n10` (playwright, Chrome) | `figures/diagrams/{trim,trim_print,assets}`, fonts | Shipped PNG / JSON assets |
| `figure2_ms` (Fig. 2) | `cd figures/diagrams; tectonic -X compile figure2_ms.tex` | `pnn/`, `trim/`, `trim_print/`, fonts | Shipped PNG assets |
| `figure3_design` (appendix study design) | `cd figures/diagrams; tectonic -X compile figure3_design.tex` | `pnn/`, `trim/`, `trim_print/`, fonts | Shipped PNG assets |

Notes:
- The paper's figure files are the outputs above, renamed: `fig11_abs_b.pdf` -> `fig_bundles_abs.pdf`,
  `fig9_small.pdf` -> `fig_single1000_small.pdf`, `fig_quant3_abs6c.pdf` -> `fig_quant3.pdf`,
  `C2_protocol_appendix.pdf` -> `fig_protocol.pdf`, `fig_main.pdf` / `fig_a_claims.pdf` -> `la5c_fig_*.pdf`,
  `figure1_mockF_n10.pdf` -> `figure1_ms.pdf`.
- Checked on the release: `make_numbers.py` from `results/` reproduces every macro of the paper's `numbers.tex` and
  `per_subject.json` byte for byte. The six table-based figures and `fig_protocol` reproduce byte for byte except the PDF
  creation date. `protocol_table.py` reproduces `protocol_hcp_sub102816.json`.
- The paper's `figure2_ms.pdf` was patched after compilation (a legend label and the input-slice image). The `.tex` was
  edited to the same content, but its compiled page is 1 pt narrower than the paper's.
- The thumbnails in `figures/diagrams/{trim,trim_print,assets}` were rendered from the imaging data earlier; their
  generating scripts were not traced, except `assets/ms_render_ms_shells.py` (documentation only, not runnable here).

## Full pipeline, one HCP subject

Example: `ID=102816`, `S=hcp_sub102816`. Methods are named by their code keys:

| Paper label | Key |
|---|---|
| LobeINR | `a2` |
| Without lobe layer | `a2ll` |
| LobeINR (fixed weighting) | `r2b`; `r2b_ss` on one shell |
| Fixed weighting, without lobe layer | `tw40`; `tw40_ss` on one shell |
| Fixed D | `a2_fixiso` |
| MSMT-CSD | `msmt_csd` (lmax 8); `msmt_csd_l4` for the protocol figure only |
| INR-MSMT-CSD | `inr_msmtcsd`; `inr_msmtcsd_ss` on one shell |
| NeSH, NODF, SHOREPred | `nesh`, `nodf`, `shorepred` |

Held-out subjects (`results/hcp/subjects.json`, `order`): 102816, 104416, 105923, 111312, 130114, 115825, 125525,
115017, 111514, 114823. SHOREPred skips 111312 and 125525 (its training subjects).

Inputs not in the repo:
- HCP_1200 unprocessed 3T diffusion (`dir95/96/97`, LR and RL) under `$HCP_RAW/sub-<ID>/unprocessed_3T_Diffusion`.
- The HCP preprocessed T1 for ACT: `$HCP_ROOT/t1/<S>/T1w_acpc_dc_restore_brain.nii.gz` (with an `md5.txt`).

### 0. Direction splits (shipped)

The splits define the training, validation and test directions of every run. They are in
`data/splits/<S>/<T>/{train,val,test,input,excluded}_indices.txt`, with `T` = `sp6` and `ss1000` for every subject and
also `sp9`, `sp12`, `sp18`, `sp24`, `sp30` (plus `spN_splits.json`) for 102816. Indices refer to the raw `dir95_LR` run
(95 volumes); `input` = b0 + train + val. `run_chain.sh` and `finalize_input.sh` read them from `$SPLITS_DIR`
(default `data/splits`).

Rule: per shell, a farthest-point order of the directions (`shared/sparse_bench/make_splits.py` `fps_order`, seed 42);
the first N directions train, the next 2 validate, the rest test. `sp6` uses N = 6 on all three shells. `ss1000` keeps
the b0s and the b=1000 directions of `sp6` and excludes the b=2000 and b=3000 volumes. To regenerate them (CPU, seconds):

```bash
for ID in 100610 102816 104416 105923 111312 111514 114823 115017 115825 125525 130114; do
  S=hcp_sub$ID; R=$HCP_RAW/sub-$ID/unprocessed_3T_Diffusion/${ID}_3T_DWI_dir95_LR
  mkdir -p $ANGULAR_SR/data/$S/raw; cp $R.bval $ANGULAR_SR/data/$S/raw/dwi.bval; cp $R.bvec $ANGULAR_SR/data/$S/raw/dwi.bvec
  $TORCH_ENV/bin/python data/make_splits_v14_unchecked.py $ID    # -> $ANGULAR_SR/data_v14/$S/splits/sp6 (+ unused settings)
done
$TORCH_ENV/bin/python data/make_splits_spN.py 102816              # -> .../hcp_sub102816/splits/sp9 ... sp30, spN_splits.json
# ss1000 needs the preprocessed sp6 input ($ANGULAR_SR/data_v14/<S>/input/sp6, step 1) and MRtrix3 on PATH:
MP=<scratch> $TORCH_ENV/bin/python data/make_ss1000.py $S       # -> <scratch>/data/$S/input/ss1000/*_indices.txt, source.json
diff -r $SPLITS_DIR/$S/sp6 $ANGULAR_SR/data_v14/$S/splits/sp6
```

`make_splits_v14.py` also compares its splits with older split files when they exist. The `_unchecked` wrapper skips
that comparison (the older files are not shipped) and computes the same splits. `make_ss1000.py` also writes a derived
single-shell NIfTI input and staging, which the paper does not use: the paper's `ss1000` input is its own PreQual chain
(`run_chain.sh $ID input_ss1000`). Point `MP` at a scratch directory so it does not write into the pipeline's `$MP/data`.
`make_splits_spN.py` was written for this release; the paper's spN files came from the same rule run inline.

We regenerated all 147 shipped files this way (with the NIfTI and staging parts of `make_ss1000.py` stubbed out).
Every file is byte-identical, except that `ss1000/source.json` stores the absolute path of the sp6 input in `from`; the
shipped copies show it as `$ANGULAR_SR/data_v14/<S>/input/sp6`.

### 1. Preprocessing (PreQual defaults with topup, one chain per input)

```bash
for CH in ref input_sp6 input_ss1000; do bash preprocessing/run_chain.sh $ID $CH; done   # + input_sp9..input_sp30 for 102816
bash preprocessing/post_subject.sh $ID
```

`post_subject.sh` runs, as their inputs appear:
- `finalize_input.sh` (+ `test_align_single.py`) per setting.
- `finalize_ref.sh` (+ `build_ref_v14.py`).
- `data/make_data.sh`, which does the staging (`data/stage.py`), the signal mask (`data/signal_mask.py`), the b=1000
  reference (`evaluation/refb/build_ref_b1000.sh`) and the scorer's reference caches (`data/prebuild_ref_caches.py`).

### 2. Consensus (reliable) reference

```bash
python evaluation/consensus_prep.py $S
```

### 3. Fit every method (GPU for the neural fields)

```bash
bash methods/baselines/run_msmt.sh $S sp6 msmt_csd 8
bash methods/baselines/run_msmt.sh $S sp6 msmt_csd_l4 4
bash methods/baselines/run_msmt.sh $S ss1000 msmt_csd 8          # 2-tissue (p0_v14.py) on one shell
for A in a2 a2ll; do bash methods/lobeinr/train_lsn.sh $S sp6 $A; bash methods/lobeinr/train_lsn.sh $S ss1000 $A; done
bash methods/lobeinr_fixed/train_ours.sh r2b $S sp6
bash methods/lobeinr_fixed/train_ours.sh tw40 $S sp6
bash methods/lobeinr_fixed/train_ours.sh r2b_ss $S ss1000
bash methods/lobeinr_fixed/train_ours.sh tw40_ss $S ss1000
bash methods/lobeinr/train_fixiso.sh $S                          # Fixed D
for T in sp6 ss1000; do
  for K in nesh nodf shorepred inr; do bash methods/baselines/run_baseline.sh $K $S $T; done   # inr needs msmt_csd first
done
```

LobeINR (`a2`, `a2ll`) runs `methods/lobeinr/train_tf.py` with the config of `methods/lobeinr_fixed/configs/<r2b|tw40|r2b_ss|tw40_ss>`
plus the learned-shell-noise flags in `train_lsn.sh`. The fixed-weighting runs use `methods/lobeinr_fixed/train_tf.py`
with `configs/<m>/config.json`. Outputs go to `$MP/runs/$S/<T>/<M>/`.

### 4. Score

Run at most one scorer per run at a time: the scorer writes the run's refit into its work folder.

```bash
for M in msmt_csd msmt_csd_l4 a2 a2ll r2b tw40 a2_fixiso nesh nodf shorepred inr_msmtcsd; do python evaluation/score_p2.py $S sp6 $M --nt 4; done
for M in msmt_csd a2 a2ll r2b_ss tw40_ss nesh nodf shorepred inr_msmtcsd_ss; do
  python evaluation/score_p2.py $S ss1000 $M --nt 4
  python evaluation/refb/score_refb.py $S ss1000 $M --nt 4       # second reference (b0 + b1000)
done
```

This writes `$MP/results/$S/<T>/<M>/metrics.json` (`score_refb.py` writes `$MP/eval/refb/fake/mp/results/`).

### 5. Tractography (final protocol: iFOD2 + ACT + GMWMI seeding, 2M streamlines, 40-250 mm)

```bash
bash tractography/act_prep.sh $S                 # then check $MP/phase2/act/$S/act_overlay.png by eye
bash tractography/final_track.sh tsref $S        # TractSeg on the reference
bash tractography/final_track.sh ref $S
for M in a2 r2b inr_msmtcsd msmt_csd a2ll tw40 nesh nodf shorepred; do bash tractography/final_track.sh run $S sp6 $M; done
for M in a2 r2b inr_msmtcsd msmt_csd a2ll tw40 nesh nodf shorepred; do bash tractography/final_track.sh fbc $S sp6 $M; done
```

This writes `$MP/results/$S/sp6/<M>/tracto_final.json`. The FBC draw ran after every subject had been tracked.

### 6. Protocol figure series (102816 only)

```bash
bash methods/lobeinr/calib_proto.sh $S sp6                       # reference gradient at sp6
for T in sp9 sp12 sp18 sp24 sp30; do
  bash methods/baselines/run_msmt.sh $S $T msmt_csd 8; bash methods/baselines/run_msmt.sh $S $T msmt_csd_l4 4
  bash methods/lobeinr/calib_proto.sh $S $T                      # lobe weights for T -> $CALIB_DIR/${S}_$T.json
  bash methods/lobeinr/train_lsn.sh $S $T a2
  bash methods/baselines/run_baseline.sh inr $S $T
  for M in msmt_csd msmt_csd_l4 a2 inr_msmtcsd; do
    if [[ $T == sp30 ]]; then python stats/score_sp30.py $S $M --nt 4; else python evaluation/score_p2.py $S $T $M --nt 4; fi
  done
done
```

The calibrated weights the paper used are shipped in `methods/lobeinr/calib/` (the default `$CALIB_DIR`).
`calib_proto.sh` skips a setting whose file exists.

### 7. Summary tables, numbers and figures

```bash
python stats/protocol_table.py                   # -> $MP/phase2/results/protocol_hcp_sub102816.json
python stats/ablation_fixiso.py                  # -> $MP/phase2/results/ablation_fixiso_n10.json
MIDL_MP=<view of $MP with results/, results_refb/, runs/, subjects.json> python stats/make_numbers.py
```

Then run the figure commands from the table above.

## LA5c (OpenNeuro ds000030)

Run from `la5c/`, with `$LA5C_RAW` and `$LA5C_ROOT` set. The output layout under `$LA5C_ROOT` is that of `results/la5c`.

```bash
cd la5c
. scripts/env.sh                                                  # sets L, LA5C and the LA5c environment
$TORCH_ENV/bin/python scripts/01c_splits_full.py <sub> ...       # L=$LA5C_ROOT (set by scripts/env.sh)
P=3 THREADS=5 bash scripts/ext/cpu_pipeline_t.sh <sub> ...        # 02 prep (ref, input), 04 voxel-wise fits, 03 stage
bash scripts/ext/run_lobeinr_t.sh <sub>                           # LobeINR (fixed weighting), step-matched, RUN=r2b_ss_steps
W=$LA5C_ROOT/full/n06_d0 $TORCH_ENV/bin/python scripts/run_inr_la5c.py <sub>   # INR-MSMT-CSD, single shell
bash scripts/run_full_score.sh <sub> ...                          # 06, 07, ref_halves38, 07c, 08 (INR=1, CTAG=_cov), then 11
L=$LA5C_ROOT $TORCH_ENV/bin/python scripts/ext/12_ext_cohort.py   # -> ext/ext_cohort.json (= results/la5c/ext/ext_cohort_all.json)
L=$LA5C_ROOT $TORCH_ENV/bin/python scripts/ext/14_bp_dirs.py --levels 6,12,24 --tag n128_24
L=$LA5C_ROOT $TORCH_ENV/bin/python figs_paper/make_figs.py
```

`ext/ext_cohort_tier1.json` is a snapshot of `12_ext_cohort.py` output taken when 125 subjects were scored.
`make_figs.py` reads it only for a cross-check.

`14_bp_dirs.py` also reads 12- and 24-direction fits (`full/n12_d0`, `full/n24_d0`) of the 128 BIPOLAR and CONTROL
subjects listed in `results/la5c/ext/bpdir_n128_24.json`. Each subject first needs its 6-direction run above (the
38-direction reference `full/ref38/<sub>` and the splits `full/n12`, `full/n24` from `01c_splits_full.py`). Then, from
`la5c/`:

```bash
LEVELS="12 24" P=3 THREADS=5 bash scripts/ext/lv_cpu_t.sh <sub> ...   # 02 input (DENOISE=0), 03 stage, 04 fits -> full/n<N>_d0/<sub>
LEVELS="12 24" bash scripts/ext/lv_gpu_t.sh <sub> ...                 # LobeINR (run_lobeinr_lv_t.sh, step-matched), INR-MSMT-CSD
LEVELS="12 24" bash scripts/ext/lv_score_t.sh <sub> ...               # 06, 07, ref_halves38, 07c, 08 (INR=1, CTAG=_cov)
```

Every 12- and 24-direction `runtime.json` records the trainer md5 of `code_steps/r2b/train_tf.py` and the env string of
`run_lobeinr_lv_t.sh`. Part of the subject-levels ran on a second machine, with copies of these wrappers that differ
only in paths. Two subjects (sub-11090, sub-11128) reused an earlier no-denoise input chain at 12 and 24 directions
instead of `lv_cpu_t.sh`.

The LA5c trainer is the HCP fixed-weighting trainer (`la5c/TRAINER_DIFF.md`).

## Notes on the shipped tables

- `results/` holds only the files that the stats and the table-based figures read. The JSON is as written by the
  pipeline, with one exception: fields that held absolute host paths or host names were removed. No script reads
  them. The removed fields are:
  - `metrics.json`: `pred`, `host`, `host_note`, `dti.ref_dti`, `refit.dir`, `refit.resp`, `signal.{mask,nf_target,sigma_file}`,
    `signal_ownmask.{nf_target,sigma_file}`, `sweep.own_R1.readout`, `tracking_fod.path`.
  - `tracto_final.json`: `command`, `timing`. The exact `tckgen` command is in `tractography/final_track.sh`.
  - `runs/*/nodf/runtime.json`: `host`.
  - LA5c `claims_r2b_ss_steps.json`: `ref_fod`.
  - LA5c `ext_cohort_*.json`: `subjects.*.host`, `training.hosts`.
  - `subjects.json`: the free-text processing notes (`approved`, `data_status`, `data_source`, `selection`,
    `new_subject_protocol`, `prequal_cost_per_new_subject`, `forbidden`, `order_note`).

  `make_numbers.py` prints the md5 of `ext_cohort_all.json` into a comment line of `numbers.tex`, so that comment
  differs from the paper's file; no macro does.
- Five held-out subjects (102816, 104416, 105923, 111312, 115825) had their LobeINR and Fixed-D inputs labelled with b0 =
  5 instead of 0. `finalize_input.sh` was corrected afterwards, and `preprocessing/fix_b0_bval.py` relabelled the files.
  `train_fixiso.sh` reproduces the b0 = 5 view for those subjects.
