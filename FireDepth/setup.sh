#!/usr/bin/env bash
# bash FireDepth/setup.sh  (WSL on the tower laptop; builds FireDepth/.venv)
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export VIRTUAL_ENV="$DIR/.venv"

dpkg -s libsm6 libice6 >/dev/null 2>&1 || sudo apt-get install -y libsm6 libice6
command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; }
[ -d "$DIR/depth-anything-3" ] || git clone https://github.com/bytedance-seed/depth-anything-3 "$DIR/depth-anything-3"
[ -d "$VIRTUAL_ENV" ] || uv venv --python 3.12 "$VIRTUAL_ENV"
uv pip install torch torchvision xformers
uv pip install -e "$DIR/depth-anything-3"
uv pip install opencv-python "numpy<2" addict ultralytics==8.4.208 "onnxruntime-gpu[cuda,cudnn]"
# The webcam is read by Windows Python, which can't start in a WSL folder.
(cd /mnt/c && py.exe -m pip install --user opencv-python)
echo "Done. Run: $VIRTUAL_ENV/bin/python $DIR/fire_depth.py"
