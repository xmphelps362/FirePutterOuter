import argparse
import json
import math
import os
import socket
import sys
import time
from pathlib import Path

os.environ.setdefault("DA3_LOG_LEVEL", "WARN")

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "FireVision"))
from fire_vision import FireDetector, drawBoxes, lowestLitCandle, minConfidence, toJson  # noqa: E402
from windows_webcam import WindowsWebcam  # noqa: E402

depthModelName = "depth-anything/DA3METRIC-LARGE"
depthModelFocal = 300.0
escKey = 27


class DepthModel:
    def __init__(self, resolution):
        import torch
        from depth_anything_3.api import DepthAnything3

        gpu = torch.cuda.is_available()
        self.model = DepthAnything3.from_pretrained(depthModelName).to("cuda" if gpu else "cpu")
        if gpu:
            self.model.model.backbone.to(torch.bfloat16)
        self.resolution = resolution

    def meters(self, image, focalPerWidth):
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        depth = self.model.inference([rgb], process_res=self.resolution).depth[0]
        depth = depth * focalPerWidth * depth.shape[1] / depthModelFocal
        return cv2.resize(depth, (image.shape[1], image.shape[0]))


def boxDepth(detection, depth):
    x1, y1, x2, y2 = detection.box
    qw, qh = (x2 - x1) / 4, (y2 - y1) / 4
    middle = depth[max(0, int(y1 + qh)):max(0, int(y2 - qh) + 1), max(0, int(x1 + qw)):max(0, int(x2 - qw) + 1)]
    middle = middle[np.isfinite(middle) & (middle > 0)]
    return float(np.median(middle)) if middle.size else math.nan


def toPoint(detection, distance, focal, width, height):
    # x right, y down, z forward, in meters
    if not math.isfinite(distance):
        return None
    u, v = detection.center
    return (u - width / 2) * distance / focal, (v - height / 2) * distance / focal, distance


def nearestLitCandle(detections, distances):
    lit = [i for i, d in enumerate(detections) if d.cls == "lit_candle" and distances[i] is not None]
    return min(lit, key=lambda i: distances[i]) if lit else lowestLitCandle(detections)


def heatmap(depth, maxMeters):
    nearness = 1.0 - np.clip(np.nan_to_num(depth, nan=maxMeters) / maxMeters, 0.0, 1.0)
    return cv2.applyColorMap((nearness * 255).astype(np.uint8), cv2.COLORMAP_TURBO)


def measure(image, frameId, arrivedAt, detector, depthModel, focalPerWidth, maxDepthAge):
    # arrivedAt is when the frame reached WSL, so camera and transport delay before that isn't counted
    timestamp = time.time() - (time.monotonic() - arrivedAt)
    depth = None
    if time.monotonic() - arrivedAt <= maxDepthAge:
        try:
            depth = depthModel.meters(image, focalPerWidth)
        except Exception as e:
            print(f"Depth failed: {e!r}", file=sys.stderr)
    frame = detector.detect(image, frameId, timestamp)
    if time.monotonic() - arrivedAt > maxDepthAge:
        depth = None
    height, width = image.shape[:2]
    focal = focalPerWidth * width
    points = [None if depth is None else toPoint(d, boxDepth(d, depth), focal, width, height)
              for d in frame.detections]
    return frame, depth, points


def main():
    parser = argparse.ArgumentParser(description="Watch tower: finds candles and how far away they are. "
                                                 "Prints one JSON line per frame.")
    parser.add_argument("--camera-index", dest="cameraIndex", type=int, default=0)
    parser.add_argument("--horizontal-fov-degrees", dest="fov", type=float, default=65.0)
    parser.add_argument("--confidence", type=float, default=minConfidence)
    parser.add_argument("--device", default="auto", help="auto, cpu, or a GPU number")
    parser.add_argument("--processing-resolution", dest="resolution", type=int, default=392,
                        help="lower is faster, multiple of 14")
    parser.add_argument("--max-depth-age", dest="maxDepthAge", type=float, default=0.5,
                        help="skip distances for frames older than this many seconds")
    parser.add_argument("--max-display-meters", dest="maxMeters", type=float, default=4.0)
    parser.add_argument("--send", metavar="HOST:PORT", help="send the closest lit candle's position to the Jetson")
    args = parser.parse_args()
    jetson = None
    if args.send:
        host, _, port = args.send.rpartition(":")
        jetson = (host, int(port))

    print("Loading models...")
    detector = FireDetector(Path(__file__).resolve().parent / "fire.onnx", conf=args.confidence, device=args.device)
    print(f"Fire model on {'GPU' if detector.gpu else 'CPU'}")
    depthModel = DepthModel(args.resolution)
    focalPerWidth = 0.5 / math.tan(math.radians(args.fov) / 2)
    sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    print("Esc to quit.")
    frameId = 0
    with WindowsWebcam(args.cameraIndex) as webcam:
        while webcam.isStreaming() and cv2.waitKey(1) & 0xFF != escKey:
            image, arrivedAt = webcam.newestFrame()
            if image is None:
                continue
            frame, depth, points = measure(image, frameId, arrivedAt, detector, depthModel, focalPerWidth,
                                           args.maxDepthAge)
            frameId += 1
            distances = [None if p is None else round(math.hypot(*p), 3) for p in points]
            target = nearestLitCandle(frame.detections, distances)
            if jetson and target is not None and points[target] is not None:
                position = [round(v, 3) for v in points[target]]
                try:
                    sender.sendto(json.dumps({"position": position}).encode(), jetson)
                except OSError as e:
                    print(f"Send failed: {e!r}", file=sys.stderr)
            print(toJson(frame, target, distance=distances,
                         position=[None if p is None else [round(v, 3) for v in p] for p in points]), flush=True)

            depthView = np.zeros_like(image) if depth is None else heatmap(depth, args.maxMeters)
            labels = ["no depth" if d is None else f"{d:.2f} m" for d in distances]
            drawBoxes(image, frame.detections, labels)
            drawBoxes(depthView, frame.detections, labels)
            cv2.imshow("Fire depth", np.hstack([image, depthView]))


if __name__ == "__main__":
    main()
