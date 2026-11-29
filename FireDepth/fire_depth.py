"""Watch tower pipeline: YOLO and Depth Anything 3 on the same frame, with each candle's position from the camera."""
from __future__ import annotations

import concurrent.futures
import math
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO_DIR / "DepthCode"), str(REPO_DIR / "FireVision")]

from depth_estimator import focal_length_per_image_width  # noqa: E402
from fire_vision import Detection, FrameResult, Rectifier, detections_json, lowest_lit_candle  # noqa: E402


def box_depth(detection: Detection, depth_meters: np.ndarray) -> float:
    # The middle of the box avoids background pixels around the candle's edges.
    x1, y1, x2, y2 = detection.box
    quarter_width, quarter_height = (x2 - x1) / 4, (y2 - y1) / 4
    center = depth_meters[int(y1 + quarter_height):int(y2 - quarter_height) + 1,
                          int(x1 + quarter_width):int(x2 - quarter_width) + 1]
    center = center[np.isfinite(center)]
    return float(np.median(center)) if center.size else math.nan


def camera_point(detection: Detection, depth: float, camera_matrix: np.ndarray) -> tuple | None:
    """The candle's center in the camera optical frame: z forward, x right, y down."""
    if not math.isfinite(depth):
        return None
    (fx, _, cx), (_, fy, cy) = camera_matrix[:2]
    u, v = detection.center
    return (u - cx) * depth / fx, (v - cy) * depth / fy, depth


def nearest_lit_candle(detections: list, positions: list) -> int | None:
    """Nearest in a straight line from the camera, or the lowest in the image while there is no depth."""
    measured = [i for i, (detection, position) in enumerate(zip(detections, positions))
                if detection.cls == "lit_candle" and position is not None]
    if measured:
        return min(measured, key=lambda i: math.hypot(*positions[i]))
    return lowest_lit_candle(detections)


@dataclass
class Measurement:
    frame_bgr: np.ndarray  # rectified, as both models saw it
    fires: FrameResult
    depth_meters: np.ndarray | None  # None when depth failed or was too late
    positions: list  # from camera_point, None without depth

    def to_json(self) -> str:
        distances = [None if p is None else round(math.hypot(*p), 3) for p in self.positions]
        positions = [None if p is None else [round(value, 3) for value in p] for p in self.positions]
        return detections_json(self.fires, nearest_lit_candle(self.fires.detections, self.positions),
                               distance=distances, position=positions)


class FireDepth:
    """YOLO and depth run in parallel on the same rectified frame. Positions are returned only if the whole
    measurement, depth included, is done within max_depth_age seconds of arrived_at; otherwise that frame gets no
    depth. A depth map is never reused for a later frame."""

    def __init__(self, fire_detector, depth_estimator, rectifier: Rectifier | None = None,
                 horizontal_fov_degrees: float = 65.0, max_depth_age: float = 0.5, clock=time.monotonic) -> None:
        self._fire_detector = fire_detector
        self._depth_estimator = depth_estimator
        self._rectifier = rectifier
        self._focal_length_per_width = focal_length_per_image_width(horizontal_fov_degrees)
        self._max_depth_age = max_depth_age
        self._clock = clock
        self._depth_thread = concurrent.futures.ThreadPoolExecutor(1)
        self._depth_job: concurrent.futures.Future | None = None

    def camera_matrix(self, width: int, height: int) -> np.ndarray:
        if self._rectifier is not None:
            return self._rectifier.camera_matrix
        focal = self._focal_length_per_width * width
        return np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]])

    def measure(self, frame_bgr: np.ndarray, frame_id: int, arrived_at: float | None = None,
                timestamp: float | None = None) -> Measurement:
        """arrived_at is when the frame arrived, on the same clock (time.monotonic by default); it defaults to now.
        timestamp is the wall-clock time reported in the JSON."""
        deadline = (self._clock() if arrived_at is None else arrived_at) + self._max_depth_age
        if self._rectifier is not None:
            frame_bgr = self._rectifier.rectify(frame_bgr)
        height, width = frame_bgr.shape[:2]
        camera_matrix = self.camera_matrix(width, height)

        # While an older frame's depth is still running, this frame gets none.
        depth_job = None
        if self._clock() < deadline and (self._depth_job is None or self._depth_job.done()):
            depth_job = self._depth_job = self._depth_thread.submit(
                self._depth_estimator.estimate_meters, frame_bgr, camera_matrix[0, 0] / width)
        fires = self._fire_detector.detect(frame_bgr, frame_id, timestamp)
        no_depth = Measurement(frame_bgr, fires, None, [None] * len(fires.detections))
        if depth_job is None:
            return no_depth
        try:
            depth_meters = depth_job.result(max(0.0, deadline - self._clock()))
        except concurrent.futures.TimeoutError:
            return no_depth
        except Exception:
            traceback.print_exc()
            return no_depth
        # result(0) still returns depth that finished late, so the deadline is checked here.
        if self._clock() > deadline:
            return no_depth
        positions = [camera_point(fire, box_depth(fire, depth_meters), camera_matrix) for fire in fires.detections]
        return Measurement(frame_bgr, fires, depth_meters, positions) if self._clock() <= deadline else no_depth
