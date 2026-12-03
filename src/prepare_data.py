"""Create leakage-safe source and target splits."""
import random
import shutil
from multiprocessing import Pool
from pathlib import Path

import yaml

from data_utils import check_class_order, convert, find_labelled, sample_source

DATA = Path("/kaggle/input")
OUT = Path("/kaggle/temp/yolo")
HIDDEN = Path("/kaggle/temp/hidden/pool_labels")
SPLITS = Path("splits")
SOURCE_VAL_SHARE = 0.10


def make_splits(cfg, pairs):
    """Source countries -> train/val. Target -> unlabelled pool + hidden test."""
    rng = random.Random(cfg["seed"])
    splits = {"source_train": [], "source_val": []}
    for country in cfg["source_countries"]:
        chosen = sample_source(pairs[country], len(cfg["classes"]), rng)
        cut = int(len(chosen) * (1 - SOURCE_VAL_SHARE))
        splits["source_train"] += chosen[:cut]
        splits["source_val"] += chosen[cut:]
        print(f"Sampled {country}: {len(chosen)}", flush=True)
    target = pairs[cfg["target_country"]]
    cut = int(len(target) * (1 - cfg["target_test_fraction"]))
    splits["target_pool"] = target[:cut]
    splits["target_test"] = target[cut:]
    return splits


def write_splits(splits, n_classes):
    """Write resized images and labels. Pool labels are stored separately."""
    shutil.rmtree(OUT, ignore_errors=True)
    shutil.rmtree(HIDDEN, ignore_errors=True)
    SPLITS.mkdir(exist_ok=True)
    for name, items in splits.items():
        image_dir = OUT / name / "images"
        label_dir = HIDDEN if name == "target_pool" else OUT / name / "labels"
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        with Pool() as pool:
            pool.map(convert, [(i, l, image_dir, label_dir, n_classes) for i, l in items])
        (SPLITS / f"{name}.txt").write_text("\n".join(i.name for i, _ in items))
        print(f"{name}: {len(items)} images", flush=True)


def check_leakage(splits, target):
    names = {k: {i.name for i, _ in v} for k, v in splits.items()}
    source = names["source_train"] | names["source_val"]
    assert not any(n.rsplit("_", 1)[0] == target for n in source), "Target in source!"
    assert not names["target_pool"] & names["target_test"], "Pool and test overlap!"
    assert not (OUT / "target_pool" / "labels").exists(), "Pool labels exposed!"
    print("Leakage checks passed")


def main():
    cfg = yaml.safe_load(Path("configs/country.yaml").read_text())
    classes, target = cfg["classes"], cfg["target_country"]
    assert target not in cfg["source_countries"], "Target must not be a source country"
    print("Scanning files...", flush=True)
    pairs = find_labelled(DATA)
    missing = [c for c in cfg["source_countries"] + [target] if c not in pairs]
    assert not missing, f"Data missing for: {missing}. Attach the dataset."
    check_class_order(pairs[target], target, len(classes))

    splits = make_splits(cfg, pairs)
    write_splits(splits, len(classes))
    check_leakage(splits, target)

    data = {"path": str(OUT), "train": "source_train/images", "val": "source_val/images",
            "test": "target_test/images", "names": dict(enumerate(classes))}
    (OUT / "data_source.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    print("Wrote", OUT / "data_source.yaml")


if __name__ == "__main__":
    main()
