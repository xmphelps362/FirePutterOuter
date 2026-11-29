"""Calibrates the tower webcam from a printed checkerboard and writes the same YAML as ROS camera_calibration.
Hold the board still at different places, distances and tilts, filling the edges too, and press Space for each.
Enter saves once there are enough. Inner corners: a board of 10x7 squares has 9x6."""
import argparse

import cv2
import numpy as np
import yaml

from fire_depth import REPO_DIR  # noqa: F401  puts DepthCode on the path
from windows_webcam import WindowsWebcam

ESCAPE_KEY, SPACE_KEY, ENTER_KEY = 27, 32, 13
MIN_VIEWS = 15


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", help="e.g. tower_camera.yaml")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--corners", default="9x6")
    parser.add_argument("--square-meters", type=float, default=0.025)
    arguments = parser.parse_args()

    columns, rows = (int(n) for n in arguments.corners.split("x"))
    board = np.zeros((rows * columns, 3), np.float32)
    board[:, :2] = np.mgrid[:columns, :rows].T.reshape(-1, 2) * arguments.square_meters
    image_corners, gray = [], None
    webcam = WindowsWebcam(arguments.camera_index)
    while webcam.is_streaming():
        key = cv2.waitKey(1)
        if key == ESCAPE_KEY:
            return
        if key == ENTER_KEY and len(image_corners) >= MIN_VIEWS:
            break
        frame_bgr, _ = webcam.take_newest_frame()
        if frame_bgr is None:
            continue
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(gray, (columns, rows))
        if found and key == SPACE_KEY:
            image_corners.append(cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),
                                                  (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)))
        cv2.drawChessboardCorners(frame_bgr, (columns, rows), corners, found)
        cv2.putText(frame_bgr, f"{len(image_corners)}/{MIN_VIEWS}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("Calibration", frame_bgr)
    if len(image_corners) < MIN_VIEWS:
        return

    height, width = gray.shape
    error, camera_matrix, distortion, _, _ = cv2.calibrateCamera(
        [board] * len(image_corners), image_corners, (width, height), None, None)
    print(f"Reprojection error {error:.2f} px (under 0.5 is good)")
    calibration = {"image_width": width, "image_height": height,
                   "camera_matrix": {"rows": 3, "cols": 3, "data": camera_matrix.ravel().tolist()},
                   "distortion_model": "plumb_bob",
                   "distortion_coefficients": {"rows": 1, "cols": 5, "data": distortion.ravel().tolist()}}
    with open(arguments.output, "w") as file:
        yaml.safe_dump(calibration, file, sort_keys=False)
    print(f"Saved {arguments.output}")


if __name__ == "__main__":
    main()
