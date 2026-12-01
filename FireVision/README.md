# FireVision (robot)

ROS Noetic package `fire_vision` for the TurtleBot's Jetson Xavier NX (JetPack 5.1). Runs YOLO on the robot camera
and publishes where the candles are. No depth model.

## One-time setup

```bash
cat /etc/nv_tegra_release                     # must show R35 (JetPack 5)
git clone https://github.com/xmphelps362/FirePutterOuter.git && cd FirePutterOuter
bash FireVision/setup_jetson.sh               # ~15 min: Jetson PyTorch + YOLO, ROS Noetic, usb_cam, catkin build
bash YoloFire/jetson/build_engine.sh YoloFire/export/fire.pt   # optional: faster TensorRT engine, used once built
```

For full power, `sudo nvpmodel -q --verbose` lists the modes; pick the 20 W 6-core one with `sudo nvpmodel -m <N>`,
then run `sudo jetson_clocks`.

Calibrate the camera at 640x480 so images are undistorted before YOLO:

```bash
sudo apt install ros-noetic-camera-calibration
rosrun camera_calibration cameracalibrator.py --size 9x6 --square 0.025 image:=/robot/usb_cam/image_raw
```

## Run

```bash
source ~/FirePutterOuter/YoloFire/jetson/.venv/bin/activate && source ~/catkin_ws/devel/setup.bash
export ROS_MASTER_URI=http://<roscore host>:11311 ROS_HOSTNAME=<this Jetson's IP>
roslaunch fire_vision fire_vision.launch camera_info_url:=file:///home/<user>/robot_camera.yaml
```

The launch file starts `usb_cam` at 640x480 on `/dev/video0` (`video_device:=/dev/videoN` to change) and the node,
under namespace `robot` (`name:=...`). If another machine publishes the camera, pass `start_camera:=false`. A
calibration made at another resolution is ignored with a warning.

## Topics

Under `/robot/`:

- `fire/bearing` (`std_msgs/Float32`): target candle's position across the image, -1 left to 1 right, NaN when no lit
  candle is in view. The target is the lowest lit candle in the image, the nearest on a flat floor.
- `fire/detections` (`std_msgs/String`): one JSON line per image with `timestamp` (the image's ROS stamp), `target`,
  and each candle's `class`, `confidence`, `box`, `center` and `bearing`.

To steer toward it: `angular.z = -k * bearing`, creep forward, and rotate slowly while the bearing is NaN. The camera
loses a tealight once it's under the bumper.

Check with `rostopic echo /robot/fire/detections` and `rostopic hz /robot/fire/bearing` (the YOLO rate).
