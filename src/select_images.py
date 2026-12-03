"""Pick up to 100 target images to label: uncertainty first, then diversity.
Usage: select_images.py <weights>. Pool labels are NOT read here."""
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from ultralytics import YOLO

POOL = Path("/kaggle/temp/yolo/target_pool/images")
TOP_N, MAX_LABELS, SEED = 400, 100, 42


def uncertainty(result):
    """1.0 when some box has confidence 0.5; 0 if nothing is detected."""
    conf = result.boxes.conf.cpu().numpy()
    return float(np.max(1 - np.abs(2 * conf - 1))) if len(conf) else 0.0


def colour_feature(path):
    """Cheap look-alike signal: colour histogram of a small thumbnail."""
    hsv = np.asarray(Image.open(path).convert("RGB").resize((32, 32)).convert("HSV"))
    hist = np.histogramdd(hsv.reshape(-1, 3), bins=(6, 4, 4), range=((0, 256),) * 3)[0]
    return hist.ravel() / hist.sum()


files = sorted(POOL.glob("*.jpg"))
# Pass the folder (not a list) so images are processed in batches.
results = YOLO(sys.argv[1]).predict(str(POOL), conf=0.05, imgsz=640, batch=32,
                                    device=0, stream=True, verbose=False)
score = {Path(r.path).name: uncertainty(r) for r in results}

top = sorted(files, key=lambda f: -score[f.name])[:TOP_N]      # most uncertain
feats = np.stack([colour_feature(f) for f in top])
order = [0]                                                    # most uncertain first
dist = np.linalg.norm(feats - feats[0], axis=1)
while len(order) < min(MAX_LABELS, len(top)):                  # farthest-point picking
    dist[order] = -1                                           # never pick twice
    nxt = int(np.argmax(dist))
    order.append(nxt)
    dist = np.minimum(dist, np.linalg.norm(feats - feats[nxt], axis=1))

smart = [top[i].name for i in order]
rand = [f.name for f in random.Random(SEED).sample(files, min(MAX_LABELS, len(files)))]
# Lists are ordered, so the first 25 and 50 are nested inside the 100.
Path("splits/selected_smart.txt").write_text("\n".join(smart))
Path("splits/selected_random.txt").write_text("\n".join(rand))
print("Pool:", len(files), "| smart:", len(set(smart)), "| random:", len(rand))
