# FirePutterOuter

Lit and unlit candle detection for the TurtleBot. Detections under 75% confidence are dropped.

## Robot

In the ROS 2 Humble container on the Jetson, with the webcam passed in (`--device /dev/video0`):

```bash
git clone https://github.com/xmphelps362/FirePutterOuter.git ~/FirePutterOuter
pip install ultralytics==8.4.208 onnx onnxruntime
```

Uses `FireVision/robot.onnx`, trained on photos from the robot's camera height. For GPU, the container needs CUDA
PyTorch and the Jetson `onnxruntime-gpu` build instead of `onnxruntime`. The node logs whether it is on the GPU or CPU.

Run:

```bash
source /opt/ros/humble/setup.bash
python3 ~/FirePutterOuter/FireVision/fire_vision_node.py
```

Publishes `/robot/fire/bearing` (`Float32`): the lowest lit candle, -1 (left) to 1 (right), NaN if none.

Options: `--ros-args -p camera:=/dev/video1 -p confidence:=0.6 -p device:=cpu`

## Watch tower

In WSL:

```bash
git clone https://github.com/xmphelps362/FirePutterOuter.git ~/FirePutterOuter
bash ~/FirePutterOuter/FireDepth/setup.sh
```

Run:

```bash
~/FirePutterOuter/FireDepth/.venv/bin/python ~/FirePutterOuter/FireDepth/fire_depth.py
```

Esc quits. Prints JSON per frame with each candle's `distance` in meters. Uses `FireVision/fire.onnx` on the GPU
if there is one, otherwise the CPU (`--device cpu` forces CPU).

To send the nearest lit candle to the Jetson, add `--send JETSON_IP:5005`. Each UDP packet is
`{"position": [x, y, z]}` in meters from the tower camera: x right, y down, z forward.

On the Jetson, in the container (needs `--network host` or `-p 5005:5005/udp`):

```bash
source /opt/ros/humble/setup.bash
python3 ~/FirePutterOuter/FireVision/tower_relay_node.py
```

This publishes `/tower/fire` (`geometry_msgs/PoseStamped`, frame `tower_camera_optical`). It still has to be
converted to the `map` frame before it can go to `/goal_pose`.

Distances are approximate: they assume a 65° horizontal field of view (`--horizontal-fov-degrees`) and no lens
distortion. Depth is dropped for frames more than 0.5 s old (`--max-depth-age`), timed from when the frame reaches
WSL.
