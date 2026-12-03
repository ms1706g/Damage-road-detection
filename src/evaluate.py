"""Score weights on one split. Usage: evaluate.py <weights> <tag> [split]"""
import sys
from pathlib import Path

import pandas as pd
import yaml
from ultralytics import YOLO

weights, tag = sys.argv[1], sys.argv[2]
split = sys.argv[3] if len(sys.argv) > 3 else "target_test"
classes = yaml.safe_load(Path("configs/country.yaml").read_text())["classes"]

data = yaml.safe_load(Path("/kaggle/temp/yolo/data_source.yaml").read_text())
data["val"] = f"{split}/images"
split_yaml = Path(f"/kaggle/temp/yolo/data_{split}.yaml")
split_yaml.write_text(yaml.safe_dump(data, sort_keys=False))

r = YOLO(weights).val(data=str(split_yaml), imgsz=640, batch=16, device=0,
                      plots=False, verbose=False)
per_class = dict(zip(r.box.ap_class_index, r.box.ap50))
row = {"tag": tag, "split": split, "mAP50": round(float(r.box.map50), 4)}
row.update({c: round(float(per_class.get(i, float("nan"))), 4) for i, c in enumerate(classes)})

out = Path("outputs")
out.mkdir(exist_ok=True)
csv = out / "results.csv"
df = pd.DataFrame([row])
if csv.exists():
    df = pd.concat([pd.read_csv(csv), df]).drop_duplicates("tag", keep="last")
df.to_csv(csv, index=False)
print(df.to_string(index=False))
