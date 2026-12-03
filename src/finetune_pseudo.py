"""Fine-tune ft_smart_100 further with pseudo-labels from the unlabelled target pool.
Pseudo-labels come from the model's own predictions (conf >= 0.6), pool only."""
import random
from pathlib import Path

import yaml
from ultralytics import YOLO

YOLO_DIR = Path("/kaggle/temp/yolo")
PSEUDO = YOLO_DIR / "pseudo"
LABELLED = Path("/kaggle/temp/ft/smart_100")      # the 100 labelled images
REPLAY = 800

lab = sorted((LABELLED / "images").glob("*.jpg"))
pseudo = sorted((PSEUDO / "images").glob("*.jpg"))
source = sorted((YOLO_DIR / "source_train" / "images").glob("*.jpg"))
replay = random.Random(42).sample(source, min(REPLAY, len(source)))

root = Path("/kaggle/temp/ft/pseudo_100"); root.mkdir(parents=True, exist_ok=True)
lines = lab * (REPLAY // len(lab)) + pseudo + replay
(root / "train.txt").write_text("\n".join(map(str, lines)))

classes = yaml.safe_load(Path("configs/country.yaml").read_text())["classes"]
data = {"path": str(root), "train": str(root / "train.txt"),
        "val": str(YOLO_DIR / "source_val" / "images"),   # never the target test set
        "names": dict(enumerate(classes))}
(root / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False))

YOLO("/kaggle/working/runs/ft_smart_100/weights/last.pt").train(
    data=str(root / "data.yaml"), epochs=10, imgsz=640, batch=32, device=0,
    optimizer="AdamW", lr0=0.0002, warmup_epochs=1, close_mosaic=3, freeze=10,
    val=False, seed=42, workers=4, plots=False,
    project="/kaggle/working/runs", name="ft_pseudo_100", exist_ok=True,
)
