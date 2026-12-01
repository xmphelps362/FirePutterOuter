import argparse
import json
from pathlib import Path

import yaml

from prepare_data import IMAGE_EXTENSIONS, ROOT, read_labels

SETS = {"test": ROOT / "data/detection/data.yaml", "small_k2": ROOT / "data/small_k2.yaml",
        "small_k3": ROOT / "data/small_k3.yaml"}
REPORTS_DIR = ROOT / "reports"
CONFIDENCES = (0.25, 0.4)
LIT = 0


def iou(a, b):
    overlap_x = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    overlap_y = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap_x * overlap_y
    return overlap_x * overlap_y / union if union > 0 else 0.0


def match_predictions(predictions, truths, threshold=0.5):
    used, confidences, hits = set(), [], []
    for confidence, box in sorted(predictions, key=lambda p: -p[0]):
        best_iou, best = max(((iou(box, t), i) for i, t in enumerate(truths) if i not in used), default=(0.0, -1))
        hit = best_iou >= threshold
        if hit:
            used.add(best)
        confidences.append(confidence)
        hits.append(hit)
    return confidences, hits


def pr_at(confidences, hits, truth_count, min_confidence):
    """(precision, or None if nothing is kept, recall)"""
    kept = [hit for confidence, hit in zip(confidences, hits) if confidence >= min_confidence]
    return (sum(kept) / len(kept) if kept else None), (sum(kept) / truth_count if truth_count else 0.0)


def lit_scores(model, data_yaml, imgsz):
    config = yaml.safe_load(Path(data_yaml).read_text())
    image_dir = Path(config["path"]) / config["test"]
    label_dir = Path(config["path"]) / config["test"].replace("images", "labels", 1)
    confidences, hits, truth_count = [], [], 0
    for image in sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS):
        result = model.predict(str(image), imgsz=imgsz, conf=min(CONFIDENCES), verbose=False)[0]
        height, width = result.orig_shape
        truths = [((cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height)
                  for cls, cx, cy, w, h in read_labels(label_dir / (image.stem + ".txt")) if cls == LIT]
        truth_count += len(truths)
        boxes = result.boxes
        predictions = [(confidence, box) for box, confidence, cls in
                       zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist()) if int(cls) == LIT]
        image_confidences, image_hits = match_predictions(predictions, truths)
        confidences += image_confidences
        hits += image_hits
    scores = {}
    for min_confidence in CONFIDENCES:
        precision, recall = pr_at(confidences, hits, truth_count, min_confidence)
        scores[f"lit_R@{min_confidence}"] = round(recall, 4)
        scores[f"lit_P@{min_confidence}"] = None if precision is None else round(precision, 4)
    return scores


def evaluate(weights, imgsz, name):
    from ultralytics import YOLO

    model = YOLO(weights)
    report = {"name": name, "weights": weights, "imgsz": imgsz, "sets": {}}
    for set_name, data in SETS.items():
        metrics = model.val(data=str(data), split="test", imgsz=imgsz, plots=False, verbose=False,
                            project=str(ROOT / "runs/val"), name=f"{name}_{set_name}", exist_ok=True)
        map50 = {model.names[int(cls)]: round(float(metrics.box.class_result(i)[2]), 4)
                 for i, cls in enumerate(metrics.box.ap_class_index)}
        report["sets"][set_name] = {"mAP50": map50, **lit_scores(model, data, imgsz)}
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / f"{name}.json").write_text(json.dumps(report, indent=1))
    return report


def table(reports):
    rows = ["| run | set | lit R @0.25 | lit P @0.25 | lit R @0.4 | lit P @0.4 | lit mAP50 | unlit mAP50 |",
            "|---|---|---|---|---|---|---|---|"]
    for report in reports:
        for set_name, s in report["sets"].items():
            rows.append(f"| {report['name']} | {set_name} | {s['lit_R@0.25']} | {s['lit_P@0.25']} | {s['lit_R@0.4']} | "
                        f"{s['lit_P@0.4']} | {s['mAP50'].get('lit_candle')} | {s['mAP50'].get('unlit_candle')} |")
    return "\n".join(rows)


def main():
    parser = argparse.ArgumentParser(description="Score a model on the test split and the shrunk tower-scale sets, "
                                                 "or --compare saved reports into reports/results.md.")
    parser.add_argument("--weights")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--name")
    parser.add_argument("--compare", nargs="+")
    args = parser.parse_args()
    if args.compare:
        results_table = table([json.loads(Path(p).read_text()) for p in args.compare])
        results = REPORTS_DIR / "results.md"
        head = results.read_text().split("<!-- table -->")[0] if results.exists() else "# Results\n\n"
        results.write_text(head + "<!-- table -->\n" + results_table + "\n")
        print(results_table)
    elif args.weights and args.name:
        print(table([evaluate(args.weights, args.imgsz, args.name)]))
    else:
        parser.error("give --weights and --name, or --compare")


if __name__ == "__main__":
    main()
