import argparse
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("DA3_LOG_LEVEL", "WARN")

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "FireVision"))
from fire_vision import (MIN_CONFIDENCE, MODEL_DIR, FireDetector, detections_json, draw_detections,  # noqa: E402
                         load_calibration, lowest_lit_candle)
from windows_webcam import WindowsWebcam  # noqa: E402

DEPTH_MODEL = "depth-anything/DA3METRIC-LARGE"
DEPTH_MODEL_FOCAL_PIXELS = 300.0
ESCAPE_KEY = 27


class DepthEstimator:
    def __init__(self, processing_resolution: int) -> None:
        import torch
        from depth_anything_3.api import DepthAnything3

        self._model = DepthAnything3.from_pretrained(DEPTH_MODEL).to("cuda")
        self._model.model.backbone.to(torch.bfloat16)
        self._processing_resolution = processing_resolution

    def estimate_meters(self, frame_bgr: np.ndarray, focal_per_width: float) -> np.ndarray:
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        depth = self._model.inference([frame_rgb], process_res=self._processing_resolution).depth[0]
        depth_meters = depth * focal_per_width * depth.shape[1] / DEPTH_MODEL_FOCAL_PIXELS
        return cv2.resize(depth_meters, (frame_bgr.shape[1], frame_bgr.shape[0]))


def box_depth(detection, depth_meters: np.ndarray) -> float:
    x1, y1, x2, y2 = detection.box
    quarter_width, quarter_height = (x2 - x1) / 4, (y2 - y1) / 4
    center = depth_meters[max(0, int(y1 + quarter_height)):max(0, int(y2 - quarter_height) + 1),
                          max(0, int(x1 + quarter_width)):max(0, int(x2 - quarter_width) + 1)]
    center = center[np.isfinite(center) & (center > 0)]
    return float(np.median(center)) if center.size else math.nan


def camera_point(detection, depth: float, camera_matrix: np.ndarray):
    """x right, y down, z forward, in meters."""
    if not math.isfinite(depth):
        return None
    (fx, _, cx), (_, fy, cy) = camera_matrix[:2]
    u, v = detection.center
    return (u - cx) * depth / fx, (v - cy) * depth / fy, depth


def nearest_lit_candle(detections: list, distances: list):
    lit = [i for i, detection in enumerate(detections) if detection.cls == "lit_candle" and distances[i] is not None]
    return min(lit, key=lambda i: distances[i]) if lit else lowest_lit_candle(detections)


def depth_heatmap(depth_meters: np.ndarray, max_meters: float) -> np.ndarray:
    nearness = 1.0 - np.clip(np.nan_to_num(depth_meters, nan=max_meters) / max_meters, 0.0, 1.0)
    return cv2.applyColorMap((nearness * 255).astype(np.uint8), cv2.COLORMAP_TURBO)


def main() -> None:
    parser = argparse.ArgumentParser(description="Watch tower: candle detection with distances. "
                                                 "Prints one JSON line per frame.")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--calibration", help="YAML from calibrate_camera.py")
    parser.add_argument("--horizontal-fov-degrees", type=float, default=65.0, help="used without --calibration")
    parser.add_argument("--confidence", type=float, default=MIN_CONFIDENCE)
    parser.add_argument("--processing-resolution", type=int, default=392, help="lower is faster, multiple of 14")
    parser.add_argument("--max-depth-age", type=float, default=0.5, help="skip depth for frames older than this (s)")
    parser.add_argument("--max-display-meters", type=float, default=4.0)
    args = parser.parse_args()

    print("Loading models...")
    rectifier = load_calibration(args.calibration) if args.calibration else None
    detector = FireDetector(MODEL_DIR / "fire.pt", conf=args.confidence)
    depth_estimator = DepthEstimator(args.processing_resolution)
    focal_per_width = 0.5 / math.tan(math.radians(args.horizontal_fov_degrees) / 2)
    print("Esc to quit.")
    frame_id = 0
    with WindowsWebcam(args.camera_index) as webcam:
        while webcam.is_streaming() and cv2.waitKey(1) & 0xFF != ESCAPE_KEY:
            frame, arrived_at = webcam.take_newest_frame()
            if frame is None:
                continue
            if rectifier is not None:
                frame = rectifier.rectify(frame)
            height, width = frame.shape[:2]
            focal = focal_per_width * width
            camera_matrix = rectifier.camera_matrix if rectifier else np.array(
                [[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]])

            depth = None
            if time.monotonic() - arrived_at <= args.max_depth_age:
                depth = depth_estimator.estimate_meters(frame, camera_matrix[0, 0] / width)
            fires = detector.detect(frame, frame_id)
            frame_id += 1
            positions = [None if depth is None else camera_point(fire, box_depth(fire, depth), camera_matrix)
                         for fire in fires.detections]
            distances = [None if p is None else round(math.hypot(*p), 3) for p in positions]
            print(detections_json(fires, nearest_lit_candle(fires.detections, distances), distance=distances,
                                  position=[None if p is None else [round(v, 3) for v in p] for p in positions]),
                  flush=True)

            heatmap = np.zeros_like(frame) if depth is None else depth_heatmap(depth, args.max_display_meters)
            notes = ["no depth" if d is None else f"{d:.2f} m" for d in distances]
            draw_detections(frame, fires.detections, notes)
            draw_detections(heatmap, fires.detections, notes)
            cv2.imshow("Fire depth", np.hstack([frame, heatmap]))


if __name__ == "__main__":
    main()
