#!/usr/bin/env python3
import math
import os

# Stops Ultralytics from pip-installing over the Jetson torch and numpy.
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import cv2
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32, String

from fire_vision import MIN_CONFIDENCE, MODEL_DIR, FireDetector, bearing, detections_json, load_calibration, \
    lowest_lit_candle

MAX_FAILED_READS = 30


def open_camera(device: str) -> cv2.VideoCapture:
    camera = cv2.VideoCapture(int(device) if device.isdigit() else device, cv2.CAP_V4L2)
    camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return camera


def main() -> None:
    rclpy.init()
    node = Node("fire_vision", namespace="robot")
    model = node.declare_parameter("model", str(MODEL_DIR / "fire.onnx")).value
    confidence = node.declare_parameter("confidence", MIN_CONFIDENCE).value
    device = node.declare_parameter("camera", "/dev/video0").value
    calibration = node.declare_parameter("calibration", "").value
    detections_publisher = node.create_publisher(String, "fire/detections", 10)
    bearing_publisher = node.create_publisher(Float32, "fire/bearing", 10)

    detector = FireDetector(model, conf=confidence)
    rectifier = load_calibration(calibration) if calibration else None
    camera = open_camera(device)
    if not camera.isOpened():
        node.get_logger().error(f"Can't open camera {device}")
        return
    node.get_logger().info(f"YOLO {model} on {device}, confidence >= {confidence}")

    frame_id, failed_reads = 0, 0
    try:
        while rclpy.ok():
            ok, frame = camera.read()
            if not ok:
                failed_reads += 1
                if failed_reads >= MAX_FAILED_READS:
                    node.get_logger().error(f"Camera {device} stopped sending frames")
                    break
                continue
            failed_reads = 0
            if rectifier is not None:
                frame = rectifier.rectify(frame)
            fires = detector.detect(frame, frame_id, node.get_clock().now().nanoseconds / 1e9)
            frame_id += 1
            target = lowest_lit_candle(fires.detections)
            detections_publisher.publish(String(data=detections_json(fires, target)))
            target_bearing = math.nan if target is None else bearing(fires.detections[target], fires.width)
            bearing_publisher.publish(Float32(data=target_bearing))
    except KeyboardInterrupt:
        pass
    finally:
        camera.release()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
