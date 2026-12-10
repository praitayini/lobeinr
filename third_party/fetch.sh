#!/bin/bash
# Fetch the upstream code, weights and fonts this repo uses but does not vendor (pins: third_party/PINS.md).
# Usage: bash third_party/fetch.sh        (needs git, curl, unzip; writes only under $THIRD_PARTY and figures/*/fonts)
set -euo pipefail
source "$(dirname "$0")/../config.sh"
mkdir -p $THIRD_PARTY
md5of() { if command -v md5sum >/dev/null; then md5sum "$1" | cut -d' ' -f1; else md5 -q "$1"; fi; }
check() { local f=$1 want=$2 got; got=$(md5of "$f"); [[ $got == "$want" ]] && echo "ok  $f" || echo "MD5 MISMATCH $f: $got (expected $want)"; }
clone() {   # clone <url> <dir> <commit>
  local url=$1 d=$THIRD_PARTY/$2 c=$3
  [[ -d $d/.git ]] || git clone --quiet "$url" "$d"
  git -C "$d" checkout --quiet "$c"
  echo "ok  $2 @ $(git -C "$d" rev-parse HEAD)"
}

# Baselines (methods/baselines/*): NODF, INR-MSMT-CSD, SHOREPred
clone https://github.com/Will-Consagra/NODF.git NODF 760fe0601514baa7950749a684b6d7af88690754
clone https://github.com/tomhend/MSMT-CSD_INR.git MSMT-CSD_INR 60afcc8dc9d0f270dbee3f34990a4a7fbb7d4ed5
clone https://github.com/xmindflow/SHOREPred.git SHOREPred 2cbbbb8379b1a536b7f91ad196a33cbe7ec22ec9

# SHOREPred released weights (link from the upstream README, section "Dataset and Pre-trained Weights")
W=$THIRD_PARTY/SHOREPred/weights/best_checkpoint_epoch_25_MSE_0.003667.pth
if [[ ! -f $W ]]; then
  mkdir -p "$(dirname "$W")"
  curl -fL -o "$W" "https://myfiles.uni-regensburg.de/filr/public-link/file-download/0447879f9fda0a6b019fdb3dd3af0003/159380/-971553823776298334/best_checkpoint_epoch_25_MSE_0.003667.pth"
fi
check "$W" 864e393b740a77cd8b83aebf8fe1fe89

# Fonts for the figures (GUST e-foundry releases): TeX Gyre Heros and Latin Modern Roman
F=$THIRD_PARTY/fonts; mkdir -p $F
[[ -f $F/texgyreheros-regular.otf ]] || { curl -fL -o $F/qhv.zip https://www.gust.org.pl/projects/e-foundry/tex-gyre/heros/qhv2.004otf.zip; unzip -jqo $F/qhv.zip '*.otf' -d $F; }
[[ -f $F/lmroman10-regular.otf ]] || { curl -fL -o $F/lm.zip https://www.gust.org.pl/projects/e-foundry/latin-modern/download/lm2.004otf.zip; unzip -jqo $F/lm.zip '*lmroman10-regular.otf' '*lmroman10-italic.otf' -d $F; }
mkdir -p $LOBEINR_REPO/figures/plots/fonts $LOBEINR_REPO/figures/diagrams/fonts
cp $F/texgyreheros-regular.otf $F/texgyreheros-bold.otf $LOBEINR_REPO/figures/plots/fonts/
cp $F/texgyreheros-regular.otf $F/texgyreheros-bold.otf $F/texgyreheros-italic.otf $F/lmroman10-regular.otf $F/lmroman10-italic.otf \
   $LOBEINR_REPO/figures/diagrams/fonts/
D=$LOBEINR_REPO/figures/diagrams/fonts
check $D/texgyreheros-regular.otf 46896831ad260afebc87cd85a7ea159a
check $D/texgyreheros-bold.otf f5f20609880fff666e17267854df804d
check $D/texgyreheros-italic.otf 418e1daec3a0c0b2d8ebb349c646ec22
check $D/lmroman10-regular.otf ae9d1b331000d544f47e5223081b7b54
check $D/lmroman10-italic.otf 4d461c73423fe2666dad2ff0dfc3ca68
