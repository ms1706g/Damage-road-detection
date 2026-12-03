"""Fine-tune the baseline on k selected target images plus some source images.
Usage: finetune.py <weights> <smart|random> <k>"""
import random
import shutil
import sys
from pathlib import Path

import yaml
from ultralytics import YOLO

weights, strategy, k = sys.argv[1], sys.argv[2], int(sys.argv[3])
YOLO_DIR = Path("/kaggle/temp/yolo")
HIDDEN = Path("/kaggle/temp/hidden/pool_labels")
REPLAY = 800   # source images mixed in so the model does not forget old classes

names = Path(f"splits/selected_{strategy}.txt").read_text().split()[:k]
root = Path(f"/kaggle/temp/ft/{strategy}_{k}")
shutil.rmtree(root, ignore_errors=True)
(root / "images").mkdir(parents=True)
(root / "labels").mkdir()
for name in names:   # only these k images get labels: this IS the label budget
    shutil.copy(YOLO_DIR / "target_pool" / "images" / name, root / "images" / name)
    label = Path(name).stem + ".txt"
    shutil.copy(HIDDEN / label, root / "labels" / label)

source = sorted((YOLO_DIR / "source_train" / "images").glob("*.jpg"))
replay = random.Random(42).sample(source, min(REPLAY, len(source)))
target = [root / "images" / n for n in names] * (REPLAY // k)   # repeat to ~50%
(root / "train.txt").write_text("\n".join(map(str, target + replay)))

classes = yaml.safe_load(Path("configs/country.yaml").read_text())["classes"]
data = {"path": str(root), "train": str(root / "train.txt"),
        "val": str(YOLO_DIR / "source_val" / "images"),   # never the target test set
        "names": dict(enumerate(classes))}
(root / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False))

YOLO(weights).train(
    data=str(root / "data.yaml"), epochs=25, imgsz=640, batch=32, device=0,
    optimizer="AdamW", lr0=0.0005, warmup_epochs=1, close_mosaic=3, freeze=10,
    val=False, seed=42, workers=4, plots=False,
    project="/kaggle/working/runs", name=f"ft_{strategy}_{k}", exist_ok=True,
)
