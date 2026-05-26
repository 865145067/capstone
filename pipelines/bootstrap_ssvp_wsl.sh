#!/usr/bin/env bash
# SSVP-SLT on WSL2 Ubuntu — reproducible bootstrap (fairseq + hydra pins + ext4 copy).
#
# Run inside Ubuntu (not from /mnt/d/... editable installs: use ~/ssvp_slt).
#
# Prerequisites:
#   - Repo cloned to Windows: e.g. D:/capstone_data/third_party/ssvp_slt
#   - Miniconda in $HOME/miniconda3 (or adjust paths below)
#
set -euo pipefail

SRC_WIN="/mnt/d/capstone_data/third_party/ssvp_slt"
DEST="$HOME/ssvp_slt"

if [[ ! -d "$SRC_WIN" ]]; then
  echo "Missing SSVP repo at $SRC_WIN — clone first (pipelines/setup_ssvp_slt.py)."
  exit 1
fi

rm -rf "$DEST"
cp -a "$SRC_WIN" "$DEST"

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda create -y -n ssvp_clean python=3.10 cmake pip=24.0 || true
conda activate ssvp_clean

# Accept Anaconda ToS if prompted (conda 2026+)
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main 2>/dev/null || true
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r 2>/dev/null || true

pip install torch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0 \
  --index-url https://download.pytorch.org/whl/cu118

conda install -y av -c conda-forge

# Pin numpy + older opencv before fairseq (avoid numpy2 + hydra conflicts)
pip install numpy==1.26.4 opencv-python-headless==4.8.1.78

cd "$DEST/fairseq-sl"
pip install -e .

conda install -y dlib -c conda-forge

cd "$DEST"
python tests/test_env.py

echo ""
echo "OK: test_env passed. Next: follow upstream DATASETS.md + translation/README.md for How2Sign."
