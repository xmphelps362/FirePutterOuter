#!/usr/bin/env bash
# bash YoloFire/jetson/run.sh [--source /dev/video1 --conf 0.4 ...]
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
source "$DIR/.venv/bin/activate"
# Stops Ultralytics from pip-installing over the Jetson torch and numpy.
export YOLO_AUTOINSTALL=false
exec python3 "$DIR/detect_camera.py" --show "$@"
