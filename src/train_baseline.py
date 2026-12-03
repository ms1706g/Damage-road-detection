"""Zero-shot baseline: train on source countries only. India is never seen."""
import sys

from ultralytics import YOLO

DATA = "/kaggle/temp/yolo/data_source.yaml"
smoke = "--smoke" in sys.argv

model = YOLO("yolo26s.pt")
settings = {"epochs": 1, "fraction": 0.03} if smoke else {"epochs": 30, "time": 1.5, "patience": 8}
model.train(
    data=DATA, imgsz=640, batch=32, device=[0, 1], workers=4, seed=42,
    project="/kaggle/working/runs", name="smoke" if smoke else "baseline",
    exist_ok=True, plots=False, **settings,
)
