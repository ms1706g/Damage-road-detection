"""Precision / recall / mAP per class for three models on the India test set,
plus a fixed set of prediction examples (truth | zero-shot | smart_100)."""
import random
from pathlib import Path

import pandas as pd
import yaml
from PIL import Image, ImageDraw
from ultralytics import YOLO

ROOT = Path("/kaggle/temp/yolo")
CLASSES = yaml.safe_load(Path("configs/country.yaml").read_text())["classes"]
DATA = ROOT / "data_target_test.yaml"          # written by evaluate.py
MODELS = {
    "zero_shot": "runs/baseline/weights/best.pt",
    "smart_100": "runs/ft_smart_100/weights/last.pt",
    "random_100": "runs/ft_random_100/weights/last.pt",
}
COLORS = ["red", "orange", "lime", "cyan"]
assert DATA.exists(), "Run evaluate.py on target_test first"

rows = []
for name, w in MODELS.items():
    box = YOLO(w).val(data=str(DATA), imgsz=640, batch=16, device=0,
                      plots=False, verbose=False).box
    rows.append(dict(model=name, cls="all", precision=box.mp, recall=box.mr,
                     mAP50=box.map50, mAP50_95=box.map))
    for k, i in enumerate(box.ap_class_index):
        rows.append(dict(model=name, cls=CLASSES[i], precision=box.p[k],
                         recall=box.r[k], mAP50=box.ap50[k], mAP50_95=box.ap[k]))
df = pd.DataFrame(rows).round(3)
Path("outputs").mkdir(exist_ok=True)
df.to_csv("outputs/metrics_detail.csv", index=False)
print(df.to_string(index=False))

# ---- prediction examples: 4 fixed random images that have >= 3 true boxes ----
img_dir, lab_dir = ROOT / "target_test/images", ROOT / "target_test/labels"
cands = [p for p in sorted(img_dir.glob("*.jpg"))
         if (lab_dir / f"{p.stem}.txt").exists()
         and len((lab_dir / f"{p.stem}.txt").read_text().split("\n")) >= 3]
picks = random.Random(42).sample(cands, 4)


def draw(img, boxes, title):
    d = ImageDraw.Draw(img)
    for c, x1, y1, x2, y2 in boxes:
        d.rectangle([x1, y1, x2, y2], outline=COLORS[int(float(c))], width=3)
    d.rectangle([0, 0, 220, 16], fill="black")
    d.text((4, 2), title, fill="white")
    return img


def truth(p, w, h):
    out = []
    for ln in (lab_dir / f"{p.stem}.txt").read_text().split("\n"):
        if ln.strip():
            c, cx, cy, bw, bh = ln.split()[:5]
            cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
            out.append((c, cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2))
    return out


models = {n: YOLO(MODELS[n]) for n in ("zero_shot", "smart_100")}
sheet = []
for p in picks:
    base = Image.open(p).convert("RGB")
    w, h = base.size
    panels = [draw(base.copy(), truth(p, w, h), "truth")]
    for n, m in models.items():
        res = m.predict(str(p), conf=0.25, imgsz=640, device=0, verbose=False)[0]
        pb = [(c, *xy) for c, xy in zip(res.boxes.cls.tolist(), res.boxes.xyxy.tolist())]
        panels.append(draw(base.copy(), pb, n))
    sheet.append(panels)

W, H = sheet[0][0].size
canvas = Image.new("RGB", (3 * W, 4 * H), "white")
for r, panels in enumerate(sheet):
    for c, im in enumerate(panels):
        canvas.paste(im.resize((W, H)), (c * W, r * H))
canvas.thumbnail((1800, 1800))
canvas.save("outputs/prediction_examples.jpg", quality=85)
print("saved outputs/prediction_examples.jpg; classes:", dict(zip(COLORS, CLASSES)))
