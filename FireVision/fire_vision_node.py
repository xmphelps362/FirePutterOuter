#!/usr/bin/env python3
import math
import os

# Stops Ultralytics from pip-installing over the Jetson torch and numpy.
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import cv2
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32, String

from fire_vision import FireDetector, bearing, lowestLitCandle, minConfidence, modelDir, toJson

maxBadReads = 30


def openCamera(device):
    cam = cv2.VideoCapture(int(device) if device.isdigit() else device, cv2.CAP_V4L2)
    cam.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cam.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cam


def pickDevice(model, device):
    if device != "auto":
        return int(device) if device.isdigit() else device
    import torch
    gpu = torch.cuda.is_available()
    if model.endswith(".onnx"):
        import onnxruntime
        gpu = gpu and "CUDAExecutionProvider" in onnxruntime.get_available_providers()
    return 0 if gpu else "cpu"


def main():
    rclpy.init()
    node = Node("fire_vision", namespace="robot")
    model = node.declare_parameter("model", str(modelDir / "fire.onnx")).value
    conf = node.declare_parameter("confidence", minConfidence).value
    camera = node.declare_parameter("camera", "/dev/video0").value
    device = pickDevice(model, node.declare_parameter("device", "auto").value)
    detectionsPub = node.create_publisher(String, "fire/detections", 10)
    bearingPub = node.create_publisher(Float32, "fire/bearing", 10)
    log = node.get_logger()

    detector = FireDetector(model, conf=conf, device=device)
    cam = openCamera(camera)
    if not cam.isOpened():
        log.error(f"Can't open camera {camera}")
        return
    log.info(f"YOLO {model} on {'GPU' if device != 'cpu' else 'CPU'}, camera {camera}, confidence >= {conf}")

    frameId, badReads = 0, 0
    try:
        while rclpy.ok():
            ok, image = cam.read()
            if not ok:
                badReads += 1
                if badReads >= maxBadReads:
                    log.error(f"Camera {camera} stopped sending frames")
                    break
                continue
            badReads = 0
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
