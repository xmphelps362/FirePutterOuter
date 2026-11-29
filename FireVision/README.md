# Fire vision (robot)

A ROS 1 Noetic node for the TurtleBot's Jetson Xavier NX (JetPack 5.1). It runs only YOLO on the robot camera, with no
depth model, and publishes where the candles are for the driving code. The watch tower laptop adds distances with
Depth Anything 3, see `FireDepth/`. `fire_vision.py` is shared by both.

## One-time setup

1. Check it's JetPack 5: `cat /etc/nv_tegra_release` should show `R35`.
2. Get the code (HTTPS, so the Jetson needs no SSH key):
   ```bash
   git clone https://github.com/xmphelps362/FirePutterOuter.git && cd FirePutterOuter
   ```
3. Run the setup (internet and sudo, about 15 minutes). It runs `YoloFire/jetson/setup_jetson.sh` (Jetson PyTorch and
   YOLO in `YoloFire/jetson/.venv`), installs ROS Noetic and `usb_cam`, links this folder into `~/catkin_ws/src` as the
   `fire_vision` package and builds it.
   ```bash
   bash FireVision/setup_jetson.sh
   ```
4. Optional, faster YOLO (several minutes; used automatically once it exists):
   ```bash
   bash YoloFire/jetson/build_engine.sh YoloFire/export/fire.pt
   ```
5. Full power: `sudo nvpmodel -q --verbose` lists the modes; pick the 20 W 6-core one with
   `sudo nvpmodel -m <its number>`, then run `sudo jetson_clocks`.
6. Calibrate the robot camera at 640x480 (`sudo apt install ros-noetic-camera-calibration`, a printed checkerboard,
   `rosrun camera_calibration cameracalibrator.py --size 9x6 --square 0.025 image:=/robot/usb_cam/image_raw`) and save
   the YAML. With it, every image is undistorted before YOLO, so bearings stay right near the edges.

## Every time

1. Plug the webcam into the Jetson. `v4l2-ctl --list-devices` should show it as `/dev/video0`; otherwise add
   `video_device:=/dev/videoN` to the launch line.
2. Join the TurtleBot's ROS network. `ROS_MASTER_URI` is the same one the Raspberry Pi and Remote PC use (Lab 0).
   Activate the venv first, so the node runs on the Python that has YOLO.
   ```bash
   source ~/FirePutterOuter/YoloFire/jetson/.venv/bin/activate && source ~/catkin_ws/devel/setup.bash
   export ROS_MASTER_URI=http://<computer running roscore>:11311 ROS_HOSTNAME=<this Jetson's IP>
   ```
3. Launch:
   ```bash
   roslaunch fire_vision fire_vision.launch camera_info_url:=file:///home/<user>/robot_camera.yaml
   ```

The launch file starts `usb_cam` at 640x480 and the node, in the namespace `name` (`robot` by default). If another
machine publishes the camera, use `start_camera:=false` and publish it as `/<name>/usb_cam/image_raw` and `camera_info`.
A calibration made at another resolution is ignored with a warning.

## Topics

Under `/robot/`:
- `fire/bearing` (`std_msgs/Float32`): where the target candle is across the image, -1 left edge to 1 right edge, NaN
  when no lit candle is in view. The target is the lit candle lowest in the image, which is the nearest one on a flat
  floor.
- `fire/detections` (`std_msgs/String`): one JSON line per image, with the image's ROS stamp as `timestamp`, `target`
  (index or null) and every candle's `class`, `confidence`, `box`, `center` and `bearing`.

For the driving code, Lab 4 Part C style: steer with `angular.z = -k * bearing` (negative bearing means the candle is
to the left), creep forward slowly, and rotate slowly to search while the bearing is NaN. The robot camera loses a
tealight once it's under the bumper, so finish the approach without it.

## Checking it works

- `rostopic echo /robot/fire/bearing` and `/robot/fire/detections`; `rostopic hz /robot/fire/bearing` is the YOLO rate.
- Report back that rate and any errors from the setup, `catkin_make` or `cv_bridge`.

Tests (no ROS or model needed): `python -m pytest FireVision/tests`
