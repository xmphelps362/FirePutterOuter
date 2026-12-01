# YoloFire

YOLO26 model that labels candles `lit_candle` or `unlit_candle`. Trained in WSL; the robot runs it through
[`FireVision`](../FireVision/README.md) and the tower through [`FireDepth`](../FireDepth/README.md).

## Train (WSL)

From `YoloFire/`, after `bash Setup/setup_env.sh` at the repo root:

```bash
source ../Setup/.venv/bin/activate
python scripts/prepare_data.py          # dataset.zip from Downloads -> data/detection
python scripts/make_small_test.py       # shrunk test sets (candles at 1/2 and 1/3 size)
yolo train cfg=train.yaml               # -> runs/detect/n640/weights/best.pt
python scripts/evaluate.py --weights runs/detect/n640/weights/best.pt --name n640
python scripts/export.py --weights runs/detect/n640/weights/best.pt   # -> export/
pytest -q
```

Results and the model choice: `reports/results.md`. Log every training run in `experiments/journal.md`.

## Retrain with new photos

Label photos from the real tower position in YOLO format, keep a copy outside `data/` (`prepare_data.py` wipes it),
copy them into `data/detection/{images,labels}/{train,val}`, then `yolo train cfg=train.yaml name=<new name>` and
repeat evaluate, export and `jetson/build_engine.sh`.

## Standalone test on the Jetson

`FireVision/setup_jetson.sh` runs `jetson/setup_jetson.sh`. To try the detector without ROS:

```bash
bash YoloFire/jetson/run.sh --source /dev/video0   # preview window, one JSON line per frame
```

## Use from Python

```python
from fire_detector import FireDetector   # YoloFire/jetson on sys.path
result = FireDetector("YoloFire/export/fire.pt").detect(frame_bgr, frame_id)
for detection in result.detections:
    print(detection.cls, detection.confidence, detection.box, detection.center)
```
