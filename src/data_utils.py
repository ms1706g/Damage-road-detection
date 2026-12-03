"""Helper functions for reading and converting RDD2022 data (YOLO labels)."""
from collections import Counter

from PIL import Image

PER_SOURCE_COUNTRY = 2250   # cap per country so training finishes in time
BACKGROUND_SHARE = 0.15     # share of images without any damage
MAX_SIDE = 640
# Dataset id -> our id. Dataset id 3 is an extra class (dropped), 4 is pothole.
CLASS_MAP = {0: 0, 1: 1, 2: 2, 4: 3}
# Box counts per class (D00, D10, D20, D40) from the RDD2022 data paper
PAPER_COUNTS = {
    "Japan": [4049, 3979, 6199, 2243], "India": [1555, 68, 2021, 3187],
    "Czech": [988, 399, 161, 197], "Norway": [8570, 1730, 468, 461],
    "United_States": [6750, 3295, 834, 135],
    "China_MotorBike": [2678, 1096, 641, 235], "China_Drone": [1426, 1263, 293, 86],
}


def find_labelled(data_dir):
    """Return {country: [(image_path, label_path), ...]} sorted by file name."""
    files = list(data_dir.rglob("*"))
    labels = {p.stem: p for p in files if p.suffix.lower() == ".txt"}
    pairs = {}
    for p in files:
        if p.suffix.lower() == ".jpg" and p.stem in labels:
            country = p.stem.rsplit("_", 1)[0]
            pairs.setdefault(country, []).append((p, labels[p.stem]))
    return {c: sorted(v, key=lambda x: x[0].name) for c, v in pairs.items()}


def read_boxes(label_path, n_classes):
    """Return YOLO lines for the damage classes, with ids mapped to ours."""
    boxes = []
    for line in label_path.read_text().splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        cls = CLASS_MAP.get(int(float(parts[0])))
        if cls is not None and cls < n_classes:
            boxes.append(" ".join([str(cls), *parts[1:]]))
    return boxes


def convert(job):
    """Resize one image and write its filtered label file."""
    image_path, label_path, image_dir, label_dir, n_classes = job
    with Image.open(image_path) as im:
        im.draft("RGB", (MAX_SIDE, MAX_SIDE))   # faster decoding of large images
        im = im.convert("RGB")
        im.thumbnail((MAX_SIDE, MAX_SIDE))
        im.save(image_dir / image_path.name, quality=92)
    boxes = read_boxes(label_path, n_classes)   # normalised, so resizing is safe
    (label_dir / f"{image_path.stem}.txt").write_text("\n".join(boxes))


def check_class_order(pairs, country, n_classes):
    """Confirm our class ids 0-3 match D00, D10, D20, D40 counts in the paper."""
    count = Counter(int(line.split()[0]) for _, label in pairs
                    for line in read_boxes(label, n_classes))
    found = [count[i] for i in range(n_classes)]
    expected = PAPER_COUNTS[country]
    print(f"{country} boxes  found: {found}  paper: {expected}", flush=True)
    assert all(abs(f - e) <= 0.05 * e + 5 for f, e in zip(found, expected)), \
        "Class counts do not match the paper; check the class mapping."


def sample_source(pairs, n_classes, rng):
    """Pick a capped subset, mostly images that contain damage."""
    shuffled = pairs[:]
    rng.shuffle(shuffled)
    damaged, empty = [], []
    for pair in shuffled:
        (damaged if read_boxes(pair[1], n_classes) else empty).append(pair)
    n_empty = min(len(empty), int(PER_SOURCE_COUNTRY * BACKGROUND_SHARE))
    chosen = damaged[:PER_SOURCE_COUNTRY - n_empty] + empty[:n_empty]
    return sorted(chosen, key=lambda x: x[0].name)
