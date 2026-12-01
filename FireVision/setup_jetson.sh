#!/usr/bin/env bash
# bash FireVision/setup_jetson.sh  (Jetson Xavier NX, JetPack 5.1; needs internet and sudo; safe to rerun)
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CATKIN_WS="${CATKIN_WS:-$HOME/catkin_ws}"

grep -q "R35" /etc/nv_tegra_release || { echo "ROS Noetic needs JetPack 5 (L4T R35): $(cat /etc/nv_tegra_release)"; exit 1; }

# Before YoloFire's apt-get update, which an old ROS source with the expired key breaks.
if ! dpkg -s ros-apt-source >/dev/null 2>&1; then
    sudo rm -f /etc/apt/sources.list.d/ros-latest.list
    sudo apt-key del F42ED6FBAB17C654 2>/dev/null || true
    wget -qO /tmp/ros-apt-source.deb \
        https://github.com/ros-infrastructure/ros-apt-source/releases/download/1.3.0/ros-apt-source_1.3.0.focal_all.deb
    sudo dpkg -i /tmp/ros-apt-source.deb
fi

bash "$REPO_DIR/YoloFire/jetson/setup_jetson.sh"

sudo apt-get install -y ros-noetic-ros-base ros-noetic-usb-cam ros-noetic-cv-bridge

mkdir -p "$CATKIN_WS/src"
rm -f "$CATKIN_WS/src/fire_depth"
[ -e "$CATKIN_WS/src/fire_vision" ] || ln -s "$REPO_DIR/FireVision" "$CATKIN_WS/src/fire_vision"
set +u  # ROS setup reads unset variables
source /opt/ros/noetic/setup.bash
set -u
(cd "$CATKIN_WS" && catkin_make)

# Round-trips an image to check cv_bridge's compiled part works with the venv's OpenCV.
PYTHONPATH="$REPO_DIR/FireVision:${PYTHONPATH:-}" "$REPO_DIR/YoloFire/jetson/.venv/bin/python" - <<'EOF'
import numpy as np
import rospy
from cv_bridge import CvBridge
from fire_vision import DEFAULT_MODEL

bridge = CvBridge()
bridge.imgmsg_to_cv2(bridge.cv2_to_imgmsg(np.zeros((2, 2, 3), np.uint8), "rgb8"), "bgr8")
print("YOLO model:", DEFAULT_MODEL)
EOF
echo "Setup done. See FireVision/README.md to run it."
