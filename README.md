# FirePutterOuter

Lit and unlit candle detection for the TurtleBot. Detections under 75% confidence are dropped.

## Robot

In the ROS 2 Humble container on the Jetson, with the webcam passed in (`--device /dev/video0`):

```bash
git clone https://github.com/xmphelps362/FirePutterOuter.git ~/FirePutterOuter
pip install ultralytics==8.4.208 onnx onnxruntime
```

Run:

```bash
source /opt/ros/humble/setup.bash
python3 ~/FirePutterOuter/FireVision/fire_vision_node.py
```

Topics:

- `/robot/fire/bearing` (`Float32`): lowest lit candle, -1 (left) to 1 (right), NaN if none
- `/robot/fire/detections` (`String`): JSON of every candle

Options: `--ros-args -p camera:=/dev/video1 -p confidence:=0.6`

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

Esc quits. Prints JSON per frame with each candle's `distance` in meters.
