from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO_DIR / "DepthCode"), str(REPO_DIR / "FireVision")]

from depth_estimator import focal_per_width  # noqa: E402
from fire_vision import Detection, FrameResult, Rectifier, detections_json, lowest_lit_candle  # noqa: E402


def box_depth(detection: Detection, depth_meters: np.ndarray) -> float:
    x1, y1, x2, y2 = detection.box
    quarter_width, quarter_height = (x2 - x1) / 4, (y2 - y1) / 4
    center = depth_meters[max(0, int(y1 + quarter_height)):max(0, int(y2 - quarter_height) + 1),
                          max(0, int(x1 + quarter_width)):max(0, int(x2 - quarter_width) + 1)]
    center = center[np.isfinite(center) & (center > 0)]
    return float(np.median(center)) if center.size else math.nan


def camera_point(detection: Detection, depth: float, camera_matrix: np.ndarray) -> tuple | None:
    """x right, y down, z forward, in meters."""
    if not math.isfinite(depth):
        return None
    (fx, _, cx), (_, fy, cy) = camera_matrix[:2]
    u, v = detection.center
    return (u - cx) * depth / fx, (v - cy) * depth / fy, depth


def nearest_lit_candle(detections: list, positions: list) -> int | None:
    measured = [i for i, (detection, position) in enumerate(zip(detections, positions))
                if detection.cls == "lit_candle" and position is not None]
    if measured:
        return min(measured, key=lambda i: math.hypot(*positions[i]))
    return lowest_lit_candle(detections)


@dataclass
class Measurement:
    frame_bgr: np.ndarray
    fires: FrameResult
    depth_meters: np.ndarray | None
    positions: list

    @property
    def distances(self) -> list:
        return [None if p is None else math.hypot(*p) for p in self.positions]

    def to_json(self) -> str:
        distances = [None if d is None else round(d, 3) for d in self.distances]
        positions = [None if p is None else [round(value, 3) for value in p] for p in self.positions]
        return detections_json(self.fires, nearest_lit_candle(self.fires.detections, self.positions),
                               distance=distances, position=positions)


class FireDepth:
    """Skips depth for a frame that is already older than max_depth_age seconds when depth would start."""

    def __init__(self, fire_detector, depth_estimator, rectifier: Rectifier | None = None,
                 horizontal_fov_degrees: float = 65.0, max_depth_age: float = 0.5) -> None:
        self._fire_detector = fire_detector
        self._depth_estimator = depth_estimator
        self._rectifier = rectifier
        self._focal_per_width = focal_per_width(horizontal_fov_degrees)
        self._max_depth_age = max_depth_age

    def camera_matrix(self, width: int, height: int) -> np.ndarray:
        if self._rectifier is not None:
            return self._rectifier.camera_matrix
        focal = self._focal_per_width * width
        return np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]])

    def measure(self, frame_bgr: np.ndarray, frame_id: int, arrived_at: float | None = None,
                timestamp: float | None = None) -> Measurement:
        """arrived_at is on time.monotonic; timestamp is the wall-clock time reported in the JSON."""
        if self._rectifier is not None:
            frame_bgr = self._rectifier.rectify(frame_bgr)
        height, width = frame_bgr.shape[:2]
        camera_matrix = self.camera_matrix(width, height)
        depth_meters = None
        if arrived_at is None or time.monotonic() - arrived_at <= self._max_depth_age:
            depth_meters = self._depth_estimator.estimate_meters(frame_bgr, camera_matrix[0, 0] / width)
        fires = self._fire_detector.detect(frame_bgr, frame_id, timestamp)
        positions = [None if depth_meters is None else camera_point(fire, box_depth(fire, depth_meters), camera_matrix)
                     for fire in fires.detections]
        return Measurement(frame_bgr, fires, depth_meters, positions)
