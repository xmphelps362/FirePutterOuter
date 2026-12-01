import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml

from prepare_data import IMAGE_EXTENSIONS, NAMES, ROOT, read_labels

WIDTH, HEIGHT = 1280, 720
MIN_BOX_PIXELS = 2.0


def mosaic_labels(labels_per_tile, k):
    boxes = []
    for i, tile_boxes in enumerate(labels_per_tile):
        row, col = divmod(i, k)
        for cls, cx, cy, w, h in tile_boxes:
            boxes.append((cls, (col + cx) / k, (row + cy) / k, w / k, h / k))
    return boxes


def build(test_dir: Path, out_dir: Path, k: int) -> int:
    image_dir = Path(test_dir) / "images" / "test"
    label_dir = Path(test_dir) / "labels" / "test"
    images = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    out_images = Path(out_dir) / "images" / "test"
    out_labels = Path(out_dir) / "labels" / "test"
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)
    for old in list(out_images.glob("*")) + list(out_labels.glob("*")):
        old.unlink()
    tiles_per_mosaic = k * k
    mosaic_count = -(-len(images) // tiles_per_mosaic)
    tile_width, tile_height = WIDTH // k, HEIGHT // k
    for mosaic in range(mosaic_count):
        canvas = np.zeros((tile_height * k, tile_width * k, 3), np.uint8)
        tiles = []
        for i in range(tiles_per_mosaic):
            path = images[(mosaic * tiles_per_mosaic + i) % len(images)]
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f"can't read {path}")
            row, col = divmod(i, k)
            canvas[row * tile_height:(row + 1) * tile_height, col * tile_width:(col + 1) * tile_width] = \
                cv2.resize(image, (tile_width, tile_height), interpolation=cv2.INTER_AREA)
            tiles.append(read_labels(label_dir / (path.stem + ".txt")))
        canvas = cv2.resize(canvas, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        boxes = [b for b in mosaic_labels(tiles, k) if b[3] * WIDTH >= MIN_BOX_PIXELS and b[4] * HEIGHT >= MIN_BOX_PIXELS]
        name = f"mosaic_k{k}_{mosaic:04d}"
        cv2.imwrite(str(out_images / f"{name}.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 95])
        (out_labels / f"{name}.txt").write_text("".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in boxes))
    return mosaic_count


def preview(out_dir: Path) -> None:
    mosaics = sorted((out_dir / "images" / "test").glob("*.jpg"))
    if not mosaics:
        return
    image = cv2.imread(str(mosaics[0]))
    for cls, x, y, w, h in read_labels(out_dir / "labels" / "test" / (mosaics[0].stem + ".txt")):
        top_left = int((x - w / 2) * WIDTH), int((y - h / 2) * HEIGHT)
        bottom_right = int((x + w / 2) * WIDTH), int((y + h / 2) * HEIGHT)
        cv2.rectangle(image, top_left, bottom_right, (0, 0, 255) if cls == 0 else (255, 200, 0), 2)
    cv2.imwrite(str(out_dir / "preview.jpg"), image)


def main():
    parser = argparse.ArgumentParser(description="Build tower-scale test sets: k x k mosaics of test photos, shrunk "
                                                 "to 1/k, in data/small_k{k}.")
    parser.add_argument("--k", type=int, nargs="+", default=[2, 3])
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    for k in args.k:
        out = args.data / f"small_k{k}"
        mosaic_count = build(args.data / "detection", out, k)
        preview(out)
        config = {"path": str(out.resolve()), "train": "images/test", "val": "images/test", "test": "images/test",
                  "names": NAMES}
        (args.data / f"small_k{k}.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        print(f"k={k}: {mosaic_count} mosaics -> {out}")


if __name__ == "__main__":
    main()
