from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fire_detector import DEFAULT_MODEL, MIN_CONFIDENCE, FireDetector, draw_detections  # noqa: E402

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")
MAX_FAILED_READS = 5


class Source:
    def __init__(self, source: str, width: int, height: int):
        self.images, self.capture = None, None
        self.live = source.isdigit() or source.startswith("/dev/video")
        if Path(source).is_dir():
            self.images = sorted(p for p in Path(source).iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
            self.ok = bool(self.images)
            return
        if self.live:
            self.capture = cv2.VideoCapture(int(source) if source.isdigit() else source, cv2.CAP_V4L2)
            self.capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        else:
            self.capture = cv2.VideoCapture(source)
        self.ok = self.capture.isOpened()

    def read(self):
        if self.images is None:
            return self.capture.read()
        while self.images:
            path = self.images.pop(0)
            frame = cv2.imread(str(path))
            if frame is not None:
                return True, frame
            print(f"skipping unreadable {path}", file=sys.stderr)
        return False, None

    def release(self):
        if self.capture is not None:
            self.capture.release()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Live candle detection. Prints one JSON line per frame; q quits.")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="default: export/fire.engine if built, else fire.pt")
    parser.add_argument("--source", default="0", help="camera index, /dev/videoN, video file or image folder")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=MIN_CONFIDENCE)
    parser.add_argument("--device", default="0")
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--save", help="write annotated video here")
    parser.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = forever)")
    args = parser.parse_args(argv)

    if args.show and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        print("--show: no display found (DISPLAY unset, e.g. over SSH); preview disabled", file=sys.stderr)
        args.show = False
    source = Source(args.source, args.width, args.height)
    if not source.ok:
        print(f"could not open camera/source: {args.source}", file=sys.stderr)
        return 2
    print(f"model: {args.model}", file=sys.stderr)
    device = int(args.device) if args.device.isdigit() else args.device
    detector = FireDetector(args.model, imgsz=args.imgsz, conf=args.conf, device=device)

    writer = None
    frame_id, failed_reads, frames_this_second, second_start = 0, 0, 0, time.monotonic()
    try:
        while args.max_frames == 0 or frame_id < args.max_frames:
            ok, frame = source.read()
            if not ok or frame is None:
                if not source.live:
                    break
                failed_reads += 1
                if failed_reads >= MAX_FAILED_READS:
                    print(f"camera stopped delivering frames ({failed_reads} failed reads)", file=sys.stderr)
                    return 1
                time.sleep(0.05)
                continue
            failed_reads = 0
            result = detector.detect(frame, frame_id)
            print(result.to_json(), flush=True)
            if args.show or args.save:
                draw_detections(frame, result.detections)
            if args.save:
                if writer is None:
                    height, width = frame.shape[:2]
                    writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), 20, (width, height))
                writer.write(frame)
            if args.show:
                cv2.imshow("fire", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            frame_id += 1
            frames_this_second += 1
            elapsed = time.monotonic() - second_start
            if elapsed >= 1.0:
                print(f"fps {frames_this_second / elapsed:.1f}", file=sys.stderr, flush=True)
                frames_this_second, second_start = 0, time.monotonic()
    except KeyboardInterrupt:
        pass
    finally:
        source.release()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
