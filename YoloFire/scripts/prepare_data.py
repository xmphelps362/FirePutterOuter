import argparse
import shutil
import sys
import zipfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ZIP = Path("/mnt/c/Users/Marks/Downloads/dataset.zip")
NAMES = {0: "lit_candle", 1: "unlit_candle"}
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")
SPLITS = ("train", "val", "test")
EXPECTED = {
    "train": {"images": 556, "lit": 482, "unlit": 796},
    "val": {"images": 123, "lit": 120, "unlit": 142},
    "test": {"images": 118, "lit": 126, "unlit": 166},
}
PREFIX = "dataset/detection/"


def read_labels(path: Path) -> list:
    if not path.exists():
        return []
    boxes = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) == 5:
            boxes.append((int(parts[0]), *map(float, parts[1:])))
    return boxes


def wanted_path(name: str) -> str | None:
    if name.startswith("__MACOSX/") or not name.startswith(PREFIX) or name.endswith("/"):
        return None
    relative = name[len(PREFIX):]
    base = relative.rsplit("/", 1)[-1]
    if base.startswith("._") or base == ".DS_Store":
        return None
    return relative if relative.startswith(("images/", "labels/")) else None


def count(detection_dir: Path) -> dict:
    counts = {}
    for split in SPLITS:
        images = [p for p in (detection_dir / "images" / split).glob("*") if p.suffix.lower() in IMAGE_EXTENSIONS]
        classes = [box[0] for label in (detection_dir / "labels" / split).glob("*.txt") for box in read_labels(label)]
        counts[split] = {"images": len(images), "lit": classes.count(0), "unlit": classes.count(1)}
    return counts


def write_yaml(detection_dir: Path) -> None:
    config = {"path": str(detection_dir.resolve()), "train": "images/train", "val": "images/val",
              "test": "images/test", "names": NAMES}
    (detection_dir / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False))


def prepare(zip_path: Path, out_dir: Path) -> dict:
    detection_dir = Path(out_dir) / "detection"
    for sub in ("images", "labels"):
        if (detection_dir / sub).exists():
            shutil.rmtree(detection_dir / sub)
    detection_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        for info in archive.infolist():
            relative = wanted_path(info.filename)
            if relative is None:
                continue
            destination = detection_dir / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as source, open(destination, "wb") as target:
                shutil.copyfileobj(source, target)
    write_yaml(detection_dir)
    return count(detection_dir)


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract the YOLO dataset from dataset.zip into data/detection.")
    parser.add_argument("--zip", type=Path, default=DEFAULT_ZIP)
    parser.add_argument("--out", type=Path, default=ROOT / "data")
    parser.add_argument("--no-check", action="store_true", help="skip the expected-count check (after adding photos)")
    args = parser.parse_args()
    counts = prepare(args.zip, args.out)
    for split in SPLITS:
        c = counts[split]
        print(f"{split:5s} images={c['images']:4d} lit={c['lit']:4d} unlit={c['unlit']:4d}")
    print("data.yaml:", (args.out / "detection" / "data.yaml").resolve())
    if not args.no_check and counts != EXPECTED:
        print("counts differ from the dataset README; use --no-check if that's expected", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
