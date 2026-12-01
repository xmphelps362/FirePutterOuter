#!/usr/bin/env python3
import math
import os

# Stops Ultralytics from pip-installing over the Jetson torch and numpy.
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import cv2
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32, String

from fire_vision import FireDetector, bearing, loadCalibration, lowestLitCandle, minConfidence, modelDir, toJson

maxBadReads = 30


def openCamera(device):
    cam = cv2.VideoCapture(int(device) if device.isdigit() else device, cv2.CAP_V4L2)
    cam.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cam.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cam


def main():
    rclpy.init()
    node = Node("fire_vision", namespace="robot")
    model = node.declare_parameter("model", str(modelDir / "fire.onnx")).value
    conf = node.declare_parameter("confidence", minConfidence).value
    device = node.declare_parameter("camera", "/dev/video0").value
    calibration = node.declare_parameter("calibration", "").value
    detectionsPub = node.create_publisher(String, "fire/detections", 10)
    bearingPub = node.create_publisher(Float32, "fire/bearing", 10)
    log = node.get_logger()

    detector = FireDetector(model, conf=conf)
    rectifier = loadCalibration(calibration) if calibration else None
    cam = openCamera(device)
    if not cam.isOpened():
        log.error(f"Can't open camera {device}")
        return
    log.info(f"YOLO {model} on {device}, confidence >= {conf}")

    frameId, badReads = 0, 0
    try:
        while rclpy.ok():
            ok, image = cam.read()
            if not ok:
                badReads += 1
                if badReads >= maxBadReads:
                    log.error(f"Camera {device} stopped sending frames")
                    break
                continue
            badReads = 0
            if rectifier:
                image = rectifier.rectify(image)
            frame = detector.detect(image, frameId, node.get_clock().now().nanoseconds / 1e9)
            frameId += 1
            target = lowestLitCandle(frame.detections)
            detectionsPub.publish(String(data=toJson(frame, target)))
            angle = math.nan if target is None else bearing(frame.detections[target], frame.width)
            bearingPub.publish(Float32(data=angle))
    except KeyboardInterrupt:
        pass
    finally:
        cam.release()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
