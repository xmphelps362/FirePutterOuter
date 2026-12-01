#!/usr/bin/env bash
# bash FireVision/setup_jetson.sh  (Jetson Xavier NX, JetPack 5.1; needs internet and sudo; safe to rerun)
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$DIR/.venv"
CATKIN_WS="$HOME/catkin_ws"
WHEELS=https://github.com/ultralytics/assets/releases/download/v0.0.0

grep -q R35 /etc/nv_tegra_release || { echo "Needs JetPack 5 (L4T R35): $(cat /etc/nv_tegra_release)"; exit 1; }

# An old ROS apt source with the expired key makes every apt-get update fail.
if ! dpkg -s ros-apt-source >/dev/null 2>&1; then
    sudo rm -f /etc/apt/sources.list.d/ros-latest.list
    sudo apt-key del F42ED6FBAB17C654 2>/dev/null || true
    wget -qO /tmp/ros-apt-source.deb \
        https://github.com/ros-infrastructure/ros-apt-source/releases/download/1.3.0/ros-apt-source_1.3.0.focal_all.deb
    sudo dpkg -i /tmp/ros-apt-source.deb
fi
sudo apt-get update
sudo apt-get install -y python3-venv libopenblas-dev v4l-utils ros-noetic-ros-base ros-noetic-usb-cam ros-noetic-cv-bridge

# --system-site-packages for JetPack's TensorRT Python bindings.
[ -d "$VENV" ] || python3 -m venv --system-site-packages "$VENV"
touch "$VENV/CATKIN_IGNORE"
"$VENV/bin/pip" install -U pip
"$VENV/bin/pip" install ultralytics==8.4.208 onnx onnxslim
"$VENV/bin/pip" install "$WHEELS/torch-2.2.0-cp38-cp38-linux_aarch64.whl" \
    "$WHEELS/torchvision-0.17.2+c1d70fe-cp38-cp38-linux_aarch64.whl"
# Jetson torch needs numpy 1.x, and opencv-python >= 4.12 needs numpy 2.
"$VENV/bin/pip" install numpy==1.23.5 opencv-python==4.11.0.86
"$VENV/bin/python" -c "import torch; assert torch.cuda.is_available(), 'torch has no CUDA'"

# Stops Ultralytics from pip-installing over the Jetson torch and numpy.
[ -f "$DIR/fire.engine" ] || YOLO_AUTOINSTALL=false "$VENV/bin/yolo" export model="$DIR/fire.pt" format=engine \
    half=True imgsz=640 device=0

mkdir -p "$CATKIN_WS/src"
[ -e "$CATKIN_WS/src/fire_vision" ] || ln -s "$DIR" "$CATKIN_WS/src/fire_vision"
set +u  # ROS setup reads unset variables
source /opt/ros/noetic/setup.bash
set -u
(cd "$CATKIN_WS" && catkin_make)
grep -q catkin_ws/devel/setup.bash ~/.bashrc || echo "source $CATKIN_WS/devel/setup.bash" >> ~/.bashrc
echo "Done. Open a new terminal and run: roslaunch fire_vision fire_vision.launch"
