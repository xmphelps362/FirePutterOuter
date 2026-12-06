# FirePutterOuter

Candle detection for the TurtleBot. The tower finds lit and unlit candles; the robot only finds lit ones. Detections
under 75% confidence are ignored.

| Part | Runs on | Folder | Model | Output |
|---|---|---|---|---|
| Watch tower | WSL laptop with a webcam | `FireDepth/` | `fire.onnx` | Position of the closest lit candle, in meters |
| Robot | Jetson, ROS 2 Humble container | `FireVision/` | `robot.onnx` | Bearing to the fire, -1 to 1 |

## Robot

Run these inside the ROS 2 container on the Jetson. Start the container with `--device /dev/video0 --network host`.

### 1. Install (once)

```bash
git clone https://github.com/xmphelps362/FirePutterOuter.git ~/FirePutterOuter
pip install ultralytics==8.4.208 onnx onnxruntime
```

For the GPU, install the Jetson build of `onnxruntime-gpu` instead of `onnxruntime`.

### 2. Run

```bash
source /opt/ros/humble/setup.bash
python3 ~/FirePutterOuter/FireVision/fire_vision_node.py
```

The first log line says whether it is on the GPU or the CPU.

### 3. Test

In a second terminal:

```bash
source /opt/ros/humble/setup.bash
ros2 topic echo /robot/fire/bearing
```

`/robot/fire/bearing` (`std_msgs/Float32`) is where the fire is across the image:

| Value | Meaning |
|---|---|
| -1 | Left edge |
| 0 | Centered |
| 1 | Right edge |
| NaN | No lit candle |

If there are several lit candles, it uses the one lowest in the image, which is usually the closest.

### Options

```bash
python3 ~/FirePutterOuter/FireVision/fire_vision_node.py --ros-args -p camera:=/dev/video1 -p confidence:=0.6 -p device:=cpu
```

## Watch tower

Run these in WSL on the tower laptop, with the webcam plugged into the laptop.

### 1. Install (once)

```bash
git clone https://github.com/xmphelps362/FirePutterOuter.git ~/FirePutterOuter
bash ~/FirePutterOuter/FireDepth/setup.sh
```

### 2. Run

```bash
~/FirePutterOuter/FireDepth/.venv/bin/python ~/FirePutterOuter/FireDepth/fire_depth.py
```

A window shows the camera image next to a depth map, with each candle's distance in meters. Esc quits. It uses
the GPU if there is one, otherwise the CPU (slow).

## Sending the tower's position to the robot

### 1. Tower

```bash
~/FirePutterOuter/FireDepth/.venv/bin/python ~/FirePutterOuter/FireDepth/fire_depth.py --send JETSON_IP:5005
```

This sends the closest lit candle to the Jetson over UDP, once per frame.

### 2. Jetson

```bash
source /opt/ros/humble/setup.bash
python3 ~/FirePutterOuter/FireVision/tower_relay_node.py
```

### 3. Test

```bash
ros2 topic echo /tower/fire
```

`/tower/fire` (`geometry_msgs/PoseStamped`) is the candle's position in meters relative to the tower camera:
x is right, y is down, z is out of the lens. It is not a map coordinate yet. It still needs converting to the
`map` frame before it can be sent to `/goal_pose`.

## Troubleshooting

| Problem | Fix |
|---|---|
| `Can't open camera` | Check `ls /dev/video*` inside the container. Try `-p camera:=/dev/video1`. |
| Nothing on `/tower/fire` | The container needs `--network host`. Check the Jetson IP on the tower. |
| Distances are off | Set the webcam's horizontal field of view with `--horizontal-fov-degrees` (default 65). |
| Candle shows "no depth" | The frame was too old by the time it was processed. Try `--max-depth-age 1.0`. |
