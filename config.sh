# Paths and tools for the LobeINR pipeline. Source it before running anything:  source config.sh
# A variable that is already set in the environment keeps its value; the defaults below are placeholders.
# Python scripts read the same names from os.environ.
export LOBEINR_REPO=${LOBEINR_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}

# Tools (versions: environment/TOOL_VERSIONS.md)
export TORCH_ENV=${TORCH_ENV:-/path/to/torch_env}                 # main venv: environment/pip_freeze_torch_env.txt
export VENV_BASELINES=${VENV_BASELINES:-/path/to/venv_baselines}  # NeSH, NODF: environment/pip_freeze_venv_baselines.txt
export TRACTO_ENV=${TRACTO_ENV:-/path/to/tracto_packages}         # TractSeg, FURY: environment/pip_freeze_tracto_packages.txt
export MRTRIX_BIN=${MRTRIX_BIN:-/path/to/mrtrix3/bin}
export FSLDIR=${FSLDIR:-/path/to/fsl}
export ANTS_DIR=${ANTS_DIR:-/path/to/ants}                         # holds bin/ and lib/
export FSL_ACT_DIR=${FSL_ACT_DIR:-$FSLDIR}                         # FSL with FIRST and standard data (5ttgen fsl)
export THIRD_PARTY=${THIRD_PARTY:-$LOBEINR_REPO/third_party}      # upstream code fetched by third_party/fetch.sh

# HCP data and work roots
export HCP_RAW=${HCP_RAW:-/path/to/HCP_raw}        # sub-<ID>/unprocessed_3T_Diffusion (HCP_1200 unprocessed 3T)
export HCP_ROOT=${HCP_ROOT:-/path/to/hcp_work}     # PreQual chains: work/<S>/<chain>, logs/, t1/<S>/ (T1w for ACT)
export DATA_ROOT=${DATA_ROOT:-$HCP_ROOT/root}      # data_v14/<S>/{input,ref}
export SPLITS_DIR=${SPLITS_DIR:-$LOBEINR_REPO/data/splits}   # direction splits <S>/<T>/*_indices.txt (shipped)
export MP=${MP:-$DATA_ROOT/midl_paper}             # experiment root: data/, runs/, eval/work/, results/, tracto/, phase2/
export ANGULAR_SR=${ANGULAR_SR:-$DATA_ROOT}        # data root read by legacy helper defaults (data/, data_v14/, results_v*/)
export CONS_ROOT=${CONS_ROOT:-$MP/phase2/consensus_ref}   # consensus (reliable) reference work dir
export HELDOUT_ROOT=${HELDOUT_ROOT:-$MP/phase2/heldout}   # data root of stats/analyze.py's module constants (unused by the paper)
export FIGS_WORK=${FIGS_WORK:-$MP/phase2/figs_n10}        # figure intermediates: work/, out/, logs/
export CALIB_DIR=${CALIB_DIR:-$LOBEINR_REPO/methods/lobeinr/calib}   # per-setting lobe-loss weights (calib_proto.sh)

# Tables shipped in results/ (make_numbers.py and the table-based figures read only these)
export MIDL_MP=${MIDL_MP:-$LOBEINR_REPO/results/hcp}
export MIDL_LA5C=${MIDL_LA5C:-$LOBEINR_REPO/results/la5c}
export MIDL_LA5C_REV=${MIDL_LA5C_REV:-midl2027-paper-v2}
export MIDL_PROTO=${MIDL_PROTO:-$LOBEINR_REPO/results/protocol_hcp_sub102816.json}
export MIDL_FIXISO=${MIDL_FIXISO:-$LOBEINR_REPO/results/ablation_fixiso_n10.json}
export NUMBERS_OUT=${NUMBERS_OUT:-$LOBEINR_REPO/out/numbers}   # numbers.tex, per_subject.json
export FIG_OUT=${FIG_OUT:-$LOBEINR_REPO/out/figures}           # table-based figure PDFs

# LA5c (OpenNeuro ds000030)
export LA5C_RAW=${LA5C_RAW:-/path/to/ds000030}         # raw BIDS copy (diffusion only)
export LA5C_ROOT=${LA5C_ROOT:-/path/to/la5c_work}      # LA5c outputs: work/, full/, ext/, ref_halves38/
export LA5C_PILOT=${LA5C_PILOT:-$LA5C_ROOT/pilot}      # pilot outputs (read only by the pilot scorer)

# Code locations inside the repo
export V14=$LOBEINR_REPO/shared/needlet_v14 BM=$LOBEINR_REPO/shared/needlet_v14/b_midl

# lobeinr_env: the shell environment of the experiment scripts (torch_env python, MRtrix3 on PATH, BLAS thread caps).
# Scripts call it themselves where they need it; sourcing config.sh alone changes nothing else.
lobeinr_env() {
  source $TORCH_ENV/bin/activate
  export PATH=$MRTRIX_BIN:$PATH
  export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} MKL_NUM_THREADS=${OMP_NUM_THREADS:-1} OPENBLAS_NUM_THREADS=${OMP_NUM_THREADS:-1}
}
