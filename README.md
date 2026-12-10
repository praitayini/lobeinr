# LobeINR: An Implicit Neural Representation with Explicit Fibers from Sparse Diffusion MRI

Code for the MIDL 2027 paper. The repository holds the code that produced every number, table and figure in the
paper, together with the per-subject score tables. From those tables, all numbers and most figures regenerate in a few
minutes on a CPU.

![Problem and idea](docs/figure1_ms.png)

*Problem and idea. (a) At six directions per shell, MSMT-CSD invents a fiber and misses a weak one that the dense
reference finds. (b) LobeINR fits one fODF field per subject, learns a weight per shell, and puts the fiber lobes
inside the loss.*

## The method in short

Clinical diffusion scans may have only six gradient directions per shell. LobeINR fits one continuous fiber
orientation distribution function (fODF) field per subject, with no training data:

- **Network.** Voxel position → random Fourier features → SiLU MLP → an order-8 spherical-harmonic white-matter fODF,
  isotropic compartments (two on three shells, one on a single shell) and S0.
- **Data loss.** A fixed multi-shell, multi-tissue CSD forward model, using responses from the subject's own input,
  turns these outputs into the predicted signal. Each shell's loss is weighted by a learned per-shell noise term
  ("learned weighting"). LobeINR (fixed weighting) instead weights every shell equally.
- **Lobe layer.** A differentiable, parameter-free layer splits each fODF into up to three Watson lobes, one per
  fiber. Two lobe losses act on these lobes during training, and the lobes are the fixels at test time.

![LobeINR](docs/figure2_ms.png)

*LobeINR. (a) A forward model with a fixed white-matter response and learned diffusivities turns the network's
outputs into the signal; the data loss learns one noise level per b-value; the lobe losses act through the lobe
layer. (b) The lobe layer finds up to three Watson lobes per fODF and refines each once.*

Evaluation:
- **Signal.** Scored on withheld directions.
- **fODFs, fixels and tractography.** Scored through one MSMT-CSD refit, against a dense reference made from two
  other runs of the same session.
- **Reliable reference.** Weak crossings are also scored against a reference that keeps only crossings reproduced
  between the two dense runs.

![Results](docs/fig_quant3.png)

*Results on 10 held-out HCP subjects, six directions per shell (SHOREPred: 8 subjects). (a)–(f) One metric per level;
the arrow gives the better direction; \* marks a significant difference from LobeINR. (g)–(j) Weak second-fiber
recall against false fixels, and its area within the false-fixel band, for all weak crossings and for weak 45–60°
crossings (reliable reference).*

## Repository map

| Folder | Contents |
|---|---|
| `preprocessing/` | PreQual v1.0.8 default steps with topup, re-implemented on FSL / MRtrix3 / ANTs; builds the input and the reference |
| `data/` | Staging, masks and the direction splits |
| `methods/lobeinr/` | LobeINR trainer (`train_tf.py`), model, lobe decomposition, prediction, run script with the paper's flags (`train_lsn.sh`) |
| `methods/lobeinr_fixed/` | LobeINR (fixed weighting) trainer and the per-setting configs |
| `methods/baselines/` | MSMT-CSD (MRtrix3), NeSH (our reimplementation), and wrappers for NODF, INR-MSMT-CSD and SHOREPred |
| `shared/` | Helper modules imported by the trainers and the scorer |
| `evaluation/` | Scoring (signal, DTI, fODF, fixels, frontier area), b=1000 reference, consensus (reliable) reference |
| `tractography/` | Final protocol: iFOD2 + ACT + GMWMI seeding, 2M streamlines; TractSeg bundles, Dice, FBC |
| `stats/` | `make_numbers.py` (every number in the paper → `numbers.tex`), ablation and protocol tables |
| `figures/` | One script per paper figure, and the sources of the diagrams (Figures 1–3) |
| `la5c/` | LA5c clinical cohort: fits, scoring, group statistics, figures |
| `results/` | Per-subject score tables (HCP and LA5c) and the summary tables the figures read |
| `environment/` | Pinned Python environments (`pip freeze`) and tool versions |
| `third_party/` | Pinned upstream repositories and `fetch.sh` |
| `config.sh` | All paths, as environment variables |
| `REPRODUCE.md` | Step-by-step reproduction: every paper output → its command, and the full pipeline |
| `PROVENANCE.tsv` | Origin and md5 of every code file copied from the paper runs |

## Setup

1. **Python.** Python 3.12 environments, pinned in `environment/`:
   - `pip_freeze_torch_env.txt`: trainers, scoring, statistics and figures (PyTorch 2.13, NumPy 2.5, DIPY 1.12)
   - `pip_freeze_venv_baselines.txt`: NeSH, NODF
   - `pip_freeze_tracto_packages.txt`: TractSeg 2.10, FURY
   SHOREPred also runs in `torch_env`; `pip_freeze_shorepred.txt` is its upstream package list, for reference only.

   Create each one with `python3.12 -m venv <env> && <env>/bin/pip install -r environment/pip_freeze_<name>.txt`.
   Add `--extra-index-url https://download.pytorch.org/whl/cu130` for the CUDA PyTorch wheels.
2. **Tools.** MRtrix3 3.0.8, FSL 6.0.7 (eddy_cuda) and ANTs 2.6.5. Exact builds are in `environment/TOOL_VERSIONS.md`.
3. **Third-party code.** `bash third_party/fetch.sh` fetches NODF, INR-MSMT-CSD and SHOREPred at the pinned
   commits, plus the SHOREPred weights and the figure fonts, and checks their md5s (`third_party/PINS.md`).
4. **Paths.** Edit the `/path/to` placeholders in `config.sh`, or export the variables, then run `source config.sh`.

A GPU is needed for eddy (`eddy_cuda`, preprocessing) and to fit the neural fields; everything else runs on a CPU.

## Data

Both datasets are public. This repository contains no images.

- **Human Connectome Project (HCP) Young Adult, 3T.**
  - Source: the unprocessed diffusion runs `dir95`, `dir96` and `dir97`, from
    [ConnectomeDB](https://db.humanconnectome.org), under the HCP Open Access Data Use Terms.
  - Subjects: 10 held-out subjects (`results/hcp/subjects.json`). Hyperparameters and the frontier band were fixed
    beforehand on a separate development subject (100610), which is not part of this evaluation.
  - Tractography also uses the HCP preprocessed T1w image.
- **LA5c (UCLA Consortium for Neuropsychiatric Phenomics).**
  - Source: [OpenNeuro ds000030](https://openneuro.org/datasets/ds000030), diffusion runs only.
  - Subjects: the subjects and groups used are listed in `results/la5c/`. The demographic columns there (age, sex,
    diagnosis, scanner) are copied from the dataset's public `participants.tsv` (CC0).

## Reproducing the paper

**From the shipped tables (minutes, CPU):**

```bash
source config.sh
bash third_party/fetch.sh                        # fonts (and the upstream baselines)
mkdir -p $NUMBERS_OUT $FIG_OUT
python stats/make_numbers.py                     # -> $NUMBERS_OUT/numbers.tex: every number in the paper
python figures/plots/fig_quant3_abs6c.py         # Figure 3
python figures/plots/fig_ablation_b.py           # ablation (appendix)
python figures/plots/fig_bundles_abs.py          # bundle Dice (appendix)
python figures/plots/fig_single1000_small.py     # one shell, b=1000 (appendix)
L=$MIDL_LA5C python la5c/figs_paper/make_figs.py # LA5c figures
```

We checked that these commands reproduce the paper's `numbers.tex` macro for macro, and its figures byte for byte
except the PDF creation date.

**From the raw data (days, GPU):** preprocessing, fitting every method, scoring and tractography. `REPRODUCE.md`
gives the commands in order for one subject and for LA5c. It also gives one table row per paper figure and table,
with its command and inputs, and marks which outputs need imaging intermediates (Figure 4, the maps, the tract
figure).

## Training and hyperparameters

- **LobeINR.** `methods/lobeinr/train_lsn.sh` runs `methods/lobeinr/train_tf.py` with the paper's settings, for the
  three-shell (`sp6`) and one-shell (`ss1000`) inputs:
  - learned per-shell weighting
  - lobe-loss weights
  - 40 epochs, seed 0, last epoch kept
- **LobeINR (fixed weighting).** `methods/lobeinr_fixed/train_ours.sh` with `methods/lobeinr_fixed/configs/<method>/config.json` (`r2b`, `tw40`, `r2b_ss`, `tw40_ss`).
- **Paper table.** The hyperparameter table in the paper's appendix (`tab:hyper`) lists the same values.

Each subject is fitted on its own data. There is no pretrained model, so no weights are shipped; a fit is the
method.

## Evaluation

`evaluation/score_p2.py` computes every metric in the paper for one run:
- signal NRMSE and SSIM on withheld directions
- DTI errors
- fODF angular correlation
- fixel matching, false fixels and weak second-fiber recall
- the frontier area over a fixed false-fixel band

`evaluation/consensus_prep.py` builds the reliable reference, and `tractography/final_track.sh` runs and scores
tractography. `stats/make_numbers.py` applies the statistical tests:
- primary endpoints: paired Wilcoxon, Holm
- secondary families: Benjamini–Hochberg

## Names in the code

| Paper | Code key |
|---|---|
| LobeINR | `a2` |
| LobeINR without lobe layer | `a2ll` |
| LobeINR (fixed weighting) | `r2b` (`r2b_ss` on one shell) |
| LobeINR (fixed weighting) without lobe layer | `tw40` (`tw40_ss` on one shell) |
| fixed diffusivities | `a2_fixiso` |
| MSMT-CSD | `msmt_csd` |
| INR-MSMT-CSD | `inr_msmtcsd` (`inr_msmtcsd_ss` on one shell) |
| NeSH, NODF, SHOREPred | `nesh`, `nodf`, `shorepred` |
| three shells, 6 fitted directions each | `sp6` |
| one shell, b=1000 | `ss1000` |

## License

No license is granted, so the default copyright applies. To reuse the code, please contact the authors.
The third-party code fetched by `third_party/fetch.sh` keeps its own license, and so do the PlotNeuralNet styles in
`figures/diagrams/pnn/` (MIT, see its `LICENSE`).
