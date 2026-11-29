"""python -m pytest FireDepth/tests (needs numpy, opencv and pyyaml, not the models)."""
import concurrent.futures
import json
import math
import sys
import threading
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "FireVision" / "tests"))
from fire_depth import (Detection, FireDepth, FrameResult, box_depth, camera_point,  # noqa: E402
                        nearest_lit_candle)
import fire_depth as fire_depth_module  # noqa: E402
from fire_vision import load_calibration  # noqa: E402
from test_fire_vision import CAMERA_MATRIX, DISTORTION, write_calibration  # noqa: E402

CAMERA = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])


class FakeClock:
    def __init__(self):
        self.now, self._lock = 100.0, threading.Lock()

    def __call__(self):
        return self.now

    def advance(self, seconds):
        with self._lock:
            self.now += seconds


class CenterCandleDetector:
    """Takes yolo_seconds on the clock, after fire_depth's depth job is done when wait_for_depth_of is set."""

    def __init__(self, clock=None, yolo_seconds=0.0):
        self.clock, self.yolo_seconds, self.wait_for_depth_of = clock, yolo_seconds, None

    def detect(self, frame, frame_id, timestamp=None):
        if self.wait_for_depth_of is not None:
            assert concurrent.futures.wait([self.wait_for_depth_of._depth_job], 5).done
        if self.clock is not None:
            self.clock.advance(self.yolo_seconds)
        return FrameResult(frame_id, 0.0, frame.shape[1], frame.shape[0],
                           [Detection("lit_candle", 0.9, (300, 220, 340, 260))])


class FakeDepth:
    """Each frame's true depth is its pixel value / 10, so a depth map from another frame shows up."""

    def __init__(self, clock=None, depth_seconds=0.0, release=None):
        self.clock, self.depth_seconds, self.release = clock, depth_seconds, release
        self.fail, self.calls = False, 0

    def estimate_meters(self, frame, focal_length_per_width):
        self.calls += 1
        if self.release is not None:
            assert self.release.wait(5)
        if self.clock is not None:
            self.clock.advance(self.depth_seconds)
        if self.fail:
            raise RuntimeError("depth failed")
        return np.full(frame.shape[:2], frame[0, 0, 0] / 10, np.float32)


def assert_no_depth_but_detections(measurement):
    assert measurement.depth_meters is None and measurement.positions == [None]
    result = json.loads(measurement.to_json())
    assert result["target"] == 0 and result["detections"][0]["distance"] is None
    assert result["detections"][0]["position"] is None


def frame(depth_meters):
    return np.full((480, 640, 3), int(depth_meters * 10), np.uint8)


def test_box_depth_ignores_invalid_depth():
    depth = np.full((100, 100), 2.0, dtype=np.float32)
    depth[40:60, 40:50] = np.nan
    assert box_depth(Detection("lit_candle", 0.9, (30, 30, 70, 70)), depth) == pytest.approx(2.0)
    assert math.isnan(box_depth(Detection("lit_candle", 0.9, (30, 30, 70, 70)), np.full((100, 100), np.nan)))


def test_camera_point():
    assert camera_point(Detection("lit_candle", 0.9, (300, 220, 340, 260)), 2.0, CAMERA) == pytest.approx((0, 0, 2))
    assert camera_point(Detection("lit_candle", 0.9, (560, 240, 580, 240)), 2.0, CAMERA)[0] == pytest.approx(1.0)
    assert camera_point(Detection("lit_candle", 0.9, (0, 0, 10, 10)), math.nan, CAMERA) is None


def test_nearest_lit_candle_uses_straight_line_distance():
    off_center = Detection("lit_candle", 0.9, (0, 0, 10, 10))
    ahead = Detection("lit_candle", 0.9, (0, 0, 10, 10))
    unlit = Detection("unlit_candle", 0.9, (0, 0, 10, 10))
    # The off-center candle is less far forward (1.0 m) but farther away (1.56 m) than the one ahead (1.4 m).
    assert nearest_lit_candle([off_center, ahead, unlit], [(1.2, 0, 1.0), (0, 0, 1.4), (0, 0, 0.3)]) == 1
    assert nearest_lit_candle([off_center, ahead], [(0.2, 0.1, 1.0), (0, 0, 1.4)]) == 0
    assert nearest_lit_candle([unlit], [(0, 0, 0.3)]) is None



def test_fresh_depth_gives_each_frame_its_own_positions():
    clock = FakeClock()
    fire_depth = FireDepth(CenterCandleDetector(clock, 0.02), FakeDepth(clock, 0.05), clock=clock)
    for meters in (1.0, 2.5, 0.8, 3.0):
        assert fire_depth.measure(frame(meters), 0).positions[0][2] == pytest.approx(meters)


def test_depth_finished_after_the_deadline_is_rejected_even_when_yolo_is_slower():
    clock = FakeClock()
    detector = CenterCandleDetector(clock, 0.25)
    fire_depth = FireDepth(detector, FakeDepth(clock, 0.10), max_depth_age=0.03, clock=clock)
    detector.wait_for_depth_of = fire_depth
    assert_no_depth_but_detections(fire_depth.measure(frame(1.0), 0))


def test_prompt_depth_is_rejected_when_the_measurement_expires():
    clock = FakeClock()
    detector = CenterCandleDetector(clock, 0.05)
    fire_depth = FireDepth(detector, FakeDepth(clock, 0.01), max_depth_age=0.03, clock=clock)
    detector.wait_for_depth_of = fire_depth
    assert_no_depth_but_detections(fire_depth.measure(frame(1.0), 0))


def test_measurement_that_expires_while_computing_positions_is_rejected(monkeypatch):
    clock = FakeClock()
    fire_depth = FireDepth(CenterCandleDetector(clock), FakeDepth(clock), max_depth_age=0.03, clock=clock)
    slow_box_depth = fire_depth_module.box_depth

    def box_depth_taking_50_ms(detection, depth_meters):
        clock.advance(0.05)
        return slow_box_depth(detection, depth_meters)

    monkeypatch.setattr(fire_depth_module, "box_depth", box_depth_taking_50_ms)
    assert_no_depth_but_detections(fire_depth.measure(frame(1.0), 0))


def test_frame_older_than_the_limit_gets_no_depth():
    clock = FakeClock()
    depth = FakeDepth(clock)
    fire_depth = FireDepth(CenterCandleDetector(clock), depth, max_depth_age=0.5, clock=clock)
    assert_no_depth_but_detections(fire_depth.measure(frame(1.0), 0, arrived_at=clock() - 0.6))
    assert depth.calls == 0
    assert fire_depth.measure(frame(2.0), 1, arrived_at=clock()).positions[0][2] == pytest.approx(2.0)


def test_processing_resumes_after_a_delayed_job_without_reusing_it():
    clock, release = FakeClock(), threading.Event()
    depth = FakeDepth(clock, release=release)
    fire_depth = FireDepth(CenterCandleDetector(clock), depth, max_depth_age=0.05, clock=clock)
    assert_no_depth_but_detections(fire_depth.measure(frame(1.0), 0))
    assert_no_depth_but_detections(fire_depth.measure(frame(2.0), 1))  # frame 0's depth is still running
    assert depth.calls == 1
    release.set()
    fire_depth._depth_job.result(5)
    assert fire_depth.measure(frame(3.0), 2).positions[0][2] == pytest.approx(3.0)


def test_repeated_failures_never_reuse_the_last_depth():
    clock = FakeClock()
    depth = FakeDepth(clock)
    fire_depth = FireDepth(CenterCandleDetector(clock), depth, clock=clock)
    assert fire_depth.measure(frame(1.0), 0).positions[0][2] == pytest.approx(1.0)
    depth.fail = True
    for frame_id in range(1, 4):
        assert_no_depth_but_detections(fire_depth.measure(frame(2.0), frame_id))
    depth.fail = False
    assert fire_depth.measure(frame(2.0), 4).positions[0][2] == pytest.approx(2.0)



@pytest.mark.parametrize("true_point", [(0.0, 0.0, 2.0), (1.0, 0.7, 2.0), (-1.1, -0.8, 2.0)])
def test_rectified_positions_are_accurate_at_center_and_edges(tmp_path, true_point):
    """A candle at a known spot through a distorting lens must come out within 2 cm at 2 m."""
    raw_pixel = cv2.projectPoints(np.array([true_point]), np.zeros(3), np.zeros(3),
                                  np.reshape(CAMERA_MATRIX, (3, 3)), np.array(DISTORTION))[0].ravel()
    raw = np.zeros((480, 640, 3), np.uint8)
    cv2.circle(raw, tuple(int(round(v)) for v in raw_pixel), 3, (255, 255, 255), -1)
    rectifier = load_calibration(write_calibration(tmp_path / "camera.yaml"))
    ys, xs = np.nonzero(rectifier.rectify(raw)[..., 0] > 127)
    u, v = xs.mean(), ys.mean()
    candle = Detection("lit_candle", 0.9, (u, v, u, v))
    assert camera_point(candle, true_point[2], rectifier.camera_matrix) == pytest.approx(true_point, abs=0.02)
