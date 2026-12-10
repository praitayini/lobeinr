# Software versions used for the paper

All HCP and LA5c processing ran on two identical Linux GPU servers. The Mac rows are the diagram and PDF tools.

| Item | Version | Notes |
|---|---|---|
| OS | Ubuntu 24.04.4 LTS, Linux 6.17 (nvidia kernel), aarch64 | both servers |
| GPU | NVIDIA GB10, driver 580.159.03, one per server | |
| CUDA | 13.0; torch built for cu130 | |
| Python | 3.12.3 (system `python3` as venv base) | `pyvenv_*.cfg` |
| `torch_env` (main) | torch 2.13.0, numpy 2.5.3, scipy 1.18.1, nibabel 5.4.2, dipy 1.12.1, scikit-image 0.26.0, matplotlib 3.11.2 | trainers, prediction, MSMT-CSD / INR-MSMT-CSD / SHOREPred wrappers, scoring, consensus reference, track scoring, `make_numbers.py`, all server-side figures. `pip_freeze_torch_env.txt` |
| `venv_baselines` | NODF (Ax / BoTorch) and NeSH; torch 2.13.0 | `pip_freeze_venv_baselines.txt` |
| `tracto_packages` | TractSeg 2.10, FURY 0.12.0, VTK 9.7.1, numpy 1.26.4, torch 2.14.1+cu130 | TractSeg reference bundles and the FURY glyph renders of `figures/maps/step2.sh` (Mesa CPU). `pip_freeze_tracto_packages.txt` |
| SHOREPred | a venv layered over `torch_env` | upstream pins (torch 2.5, numpy < 2) have no GB10 build. `pip_freeze_shorepred.txt` |
| MRtrix3 | 3.0.8-56-g6735cfa3 | same build on both servers |
| FSL | 6.0.7.23 (bet, flirt, topup, eddy_cuda; FIRST and standard data for ACT) | |
| ANTs | 2.6.5.dev1-g85d555d | N4 via `dwibiascorrect ants` |
| PreQual | not run as a container | `preprocessing/prequal_native.py` re-implements the PreQual v1.0.8 (dtiQA_v7) default steps on the host FSL / MRtrix3 / ANTs, with eddy_cuda in place of eddy_openmp |
| Mac: Python | 3.12 with matplotlib 3.9.4, numpy 2.3.5, PyMuPDF 1.26.7, playwright 1.62.0 (Chrome channel) | `fig_protocol`, Figure 1 SVG build and render, the `fig_maps_merged` PDF merge |
| Mac: TeX | tectonic 0.17.0 | `figure2_ms.tex`, `figure3_design.tex` |
| Fonts | TeX Gyre Heros (regular, bold, italic) and Latin Modern Roman 10 (regular, italic) | not vendored; see `third_party/fetch.sh` |

Rebuild a venv with `python3.12 -m venv V && V/bin/pip install -r pip_freeze_<name>.txt`
(add `--extra-index-url https://download.pytorch.org/whl/cu130` for the CUDA torch wheels).
