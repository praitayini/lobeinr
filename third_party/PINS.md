# Third-party code, weights and fonts

None of these are vendored. `bash third_party/fetch.sh` puts them under `$THIRD_PARTY` (default `third_party/`) and the
fonts under `figures/plots/fonts/` and `figures/diagrams/fonts/`. It checks every md5 listed here.

## Baselines

| Method | Repository | Commit | Used by |
|---|---|---|---|
| NODF | https://github.com/Will-Consagra/NODF | `760fe0601514baa7950749a684b6d7af88690754` | `methods/baselines/nodf/nodf_run.py` (arguments: `NODF_ARGS.txt`) |
| INR-MSMT-CSD | https://github.com/tomhend/MSMT-CSD_INR | `60afcc8dc9d0f270dbee3f34990a4a7fbb7d4ed5` | `methods/baselines/inr_msmtcsd/` (upstream code unmodified; shims in `inr_msmtcsd.py`) |
| SHOREPred | https://github.com/xmindflow/SHOREPred | `2cbbbb8379b1a536b7f91ad196a33cbe7ec22ec9` | `methods/baselines/shorepred/run_shorepred.py` |
| SHOREPred weights | `best_checkpoint_epoch_25_MSE_0.003667.pth`, from the download link in the SHOREPred README | md5 `864e393b740a77cd8b83aebf8fe1fe89` | inference only, no retraining |

NeSH has no official code. `methods/baselines/nesh/nesh_run.py` is our reimplementation.
MSMT-CSD is MRtrix3 (`dwi2response dhollander`, `dwi2fod msmt_csd`); see `environment/TOOL_VERSIONS.md`.

## Other tools

- PreQual: not run as a container. `preprocessing/prequal_native.py` re-implements the PreQual v1.0.8 (dtiQA_v7)
  default steps on FSL / MRtrix3 / ANTs. No PreQual code is used.
- TractSeg 2.10 (in the `tracto_packages` venv). It downloads its pretrained weights into `$HOME/.tractseg` on first
  use; `tractography/tractseg_p2.py` sets `HOME=$MP/phase2/tractseg_home`.
- PlotNeuralNet (https://github.com/HarisIqbal88/PlotNeuralNet, MIT): the TikZ styles in `figures/diagrams/pnn/`
  (`Ball.sty`, `Box.sty`, `RightBandedBox.sty`, `init.tex`) are vendored with their `LICENSE`, because Figures 2 and 3
  need them to compile. The upstream commit they came from was not recorded.

## Fonts (GUST e-foundry, GUST Font License)

| File | md5 | Used by |
|---|---|---|
| `texgyreheros-regular.otf` | `46896831ad260afebc87cd85a7ea159a` | all matplotlib figures, Figures 1-3 |
| `texgyreheros-bold.otf` | `f5f20609880fff666e17267854df804d` | all matplotlib figures, Figures 1-3 |
| `texgyreheros-italic.otf` | `418e1daec3a0c0b2d8ebb349c646ec22` | Figure 1 |
| `lmroman10-regular.otf` | `ae9d1b331000d544f47e5223081b7b54` | Figure 1 |
| `lmroman10-italic.otf` | `4d461c73423fe2666dad2ff0dfc3ca68` | Figure 1 |

TeX Gyre Heros: https://www.gust.org.pl/projects/e-foundry/tex-gyre/heros. Latin Modern:
https://www.gust.org.pl/projects/e-foundry/latin-modern. If a release has different bytes than the md5s above, the
figures still render, but text metrics can shift slightly.
