# FirePutterOuter

Finds lit and unlit candles for the ENEE408I TurtleBot 3. All detections under 75% confidence are dropped.

- `FireVision/`: the robot. A ROS Noetic node on the Jetson that publishes where the candles are.
- `FireDepth/`: the watch tower. A laptop that also measures how far away each candle is.

## Robot (Jetson Xavier NX, JetPack 5.1)

Once, with internet (about 20 minutes):

```bash
git clone https://github.com/xmphelps362/FirePutterOuter.git ~/FirePutterOuter
bash ~/FirePutterOuter/FireVision/setup_jetson.sh
```

Every time, with the webcam plugged in and `roscore` running on the TurtleBot network:

```bash
roslaunch fire_vision fire_vision.launch
```

It publishes, under `/robot/`:

- `fire/bearing` (`Float32`): where the lowest lit candle in the image (the nearest on a flat floor) is, from -1 at
  the left edge to 1 at the right, NaN when none is in view. Steer with `angular.z = -k * bearing`.
- `fire/detections` (`String`): one JSON line per image with every candle's `class`, `confidence`, `box` and `bearing`.

Check it with `rostopic echo /robot/fire/bearing`. If the webcam isn't `/dev/video0`, add
`video_device:=/dev/video1`.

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
