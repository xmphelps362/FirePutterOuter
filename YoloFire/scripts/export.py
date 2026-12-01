import argparse
import json
import shutil
from pathlib import Path

from ultralytics import YOLO

EXPORT_DIR = Path(__file__).resolve().parents[1] / "export"
TOWER_CONFIDENCE = 0.75


def main():
    parser = argparse.ArgumentParser(description="Package a trained model as export/fire.pt, fire.onnx and meta.json.")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()
    EXPORT_DIR.mkdir(exist_ok=True)
    model = YOLO(args.weights)
    shutil.copy(model.export(format="onnx", imgsz=args.imgsz, opset=17, simplify=True), EXPORT_DIR / "fire.onnx")
    shutil.copy(args.weights, EXPORT_DIR / "fire.pt")
    meta = {"imgsz": args.imgsz, "names": model.names, "tower_conf": TOWER_CONFIDENCE, "source_weights": args.weights}
    (EXPORT_DIR / "meta.json").write_text(json.dumps(meta, indent=1))
    print("wrote", ", ".join(str(p) for p in sorted(EXPORT_DIR.iterdir())))


if __name__ == "__main__":
    main()
