import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "DepthCode"))
from windows_webcam import WindowsWebcam  # noqa: E402

ESCAPE_KEY, SPACE_KEY = 27, 32
ENTER_KEYS = (10, 13)
MIN_VIEWS = 15


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrates the tower webcam from a printed checkerboard and writes "
                                                 "the same YAML as ROS camera_calibration.")
    parser.add_argument("output", help="e.g. tower_camera.yaml")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--corners", default="9x6", help="inner corners: a board of 10x7 squares has 9x6")
    parser.add_argument("--square-meters", type=float, default=0.025)
    args = parser.parse_args()

    columns, rows = (int(n) for n in args.corners.split("x"))
    board = np.zeros((rows * columns, 3), np.float32)
    board[:, :2] = np.mgrid[:columns, :rows].T.reshape(-1, 2) * args.square_meters
    image_corners, gray, save_requested = [], None, False
    print(f"Hold the board still at different places, distances and tilts, filling the edges too. "
          f"Space saves a view, Enter calibrates once there are {MIN_VIEWS}, Esc quits.")
    with WindowsWebcam(args.camera_index) as webcam:
        while webcam.is_streaming():
            key = cv2.waitKey(1) & 0xFF
            if key == ESCAPE_KEY:
                return
            if key in ENTER_KEYS and len(image_corners) >= MIN_VIEWS:
                break
            save_requested = save_requested or key == SPACE_KEY
            frame_bgr, _ = webcam.take_newest_frame()
            if frame_bgr is None:
                continue
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            found, corners = cv2.findChessboardCorners(gray, (columns, rows))
            if found and save_requested:
                image_corners.append(cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),
                                                      (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)))
            save_requested = False
            cv2.drawChessboardCorners(frame_bgr, (columns, rows), corners, found)
            cv2.putText(frame_bgr, f"{len(image_corners)}/{MIN_VIEWS}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 255, 0), 2)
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
    with open(args.output, "w") as file:
        yaml.safe_dump(calibration, file, sort_keys=False)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
