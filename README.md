# FirePutterOuter

Finds lit and unlit candles for the ENEE408I TurtleBot 3. All detections under 75% confidence are dropped.

- `FireVision/`: the robot. A ROS 2 Humble node on the Jetson that publishes where the candles are.
- `FireDepth/`: the watch tower. A laptop that also measures how far away each candle is.

## Robot (inside the team's ROS 2 Humble container on the Jetson)

The container needs the repo and the webcam (`--device /dev/video0`). Once, inside it:

```bash
git clone https://github.com/xmphelps362/FirePutterOuter.git ~/FirePutterOuter
pip install ultralytics==8.4.208 onnx onnxruntime   # skip any the container already has
```

Every time:

```bash
source /opt/ros/humble/setup.bash
python3 ~/FirePutterOuter/FireVision/fire_vision_node.py
```

It publishes, under `/robot/`:

- `fire/bearing` (`std_msgs/Float32`): where the lowest lit candle in the image (the nearest on a flat floor) is,
  from -1 at the left edge to 1 at the right, NaN when none is in view. Steer with `angular.z = -k * bearing`.
- `fire/detections` (`std_msgs/String`): one JSON line per frame with every candle's `class`, `confidence`, `box` and
  `bearing`.

Check it from any machine with the same `ROS_DOMAIN_ID`: `ros2 topic echo /robot/fire/bearing`.

The node runs `FireVision/fire.onnx` with ONNX Runtime. It uses the GPU if the container's `onnxruntime` has CUDA
support, and the CPU otherwise.

Options go after `--ros-args`, e.g. `-p camera:=/dev/video1 -p confidence:=0.6`. `-p model:=<path>` picks another
model file. `-p calibration:=camera.yaml` undistorts each frame with a ROS camera calibration file made at 640x480.

## Watch tower (Windows laptop with WSL and an NVIDIA GPU)

Once, in WSL (Windows also needs Python installed, for the webcam):

```bash
git clone https://github.com/xmphelps362/FirePutterOuter.git ~/FirePutterOuter
bash ~/FirePutterOuter/FireDepth/setup.sh
```

Every time:

```bash
~/FirePutterOuter/FireDepth/.venv/bin/python ~/FirePutterOuter/FireDepth/fire_depth.py
```

A window shows the camera and a depth heatmap with each candle's distance. Esc quits. It prints one JSON line per
frame: the robot's fields plus `distance` (meters) and `position` (`[x, y, z]` meters: right, down, forward), and
`target`, the nearest lit candle. "No frames from camera 0" means the webcam is unplugged or in use by another app.

Optional, for better distances near the image edges: print a checkerboard of 10x7 squares, 25 mm each, then

```bash
~/FirePutterOuter/FireDepth/.venv/bin/python ~/FirePutterOuter/FireDepth/calibrate_camera.py tower_camera.yaml
```

Press Space at 15 board poses covering the whole image, then Enter. After that, add `--calibration tower_camera.yaml`
to the run command.
