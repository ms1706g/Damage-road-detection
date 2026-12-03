"""Detections on target test frames -> 100 m stretch scores -> budgeted repair plan.
Usage: repair_plan.py <weights>"""
import math
import sys
from pathlib import Path

import matplotlib
import pandas as pd
import yaml
from ultralytics import YOLO

from planning import compare, locate, remove_duplicates, stretch_table

matplotlib.use("Agg")
import matplotlib.pyplot as plt

TEST = Path("/kaggle/temp/yolo/target_test")
OUT = Path("outputs")


def main():
    classes = yaml.safe_load(Path("configs/country.yaml").read_text())["classes"]
    cfg = yaml.safe_load(Path("configs/costs.yaml").read_text())
    spacing, budget = cfg["frame_spacing_m"], cfg["monthly_budget"]
    files = sorted((TEST / "images").glob("*.jpg"))   # file-name order = road order
    index = {f.name: i for i, f in enumerate(files)}

    detections, actual = [], []
    for r in YOLO(sys.argv[1]).predict(str(TEST / "images"), conf=cfg["confidence_threshold"],
                                       imgsz=640, batch=32, device=0, stream=True,
                                       verbose=False):
        i = index[Path(r.path).name]
        for c, p, (x, y, _, h) in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(),
                                      r.boxes.xywhn.tolist()):
            detections.append(locate(i, int(c), p, x, y, h, spacing))
    for i, f in enumerate(files):   # true labels: used only to judge the plans
        for line in (TEST / "labels" / f"{f.stem}.txt").read_text().splitlines():
            c, x, y, _, h = map(float, line.split())
            actual.append(locate(i, int(c), 1.0, x, y, h, spacing))

    unique, true_unique = remove_duplicates(detections), remove_duplicates(actual)
    n = math.ceil(len(files) * spacing / cfg["stretch_length_m"])
    pred = stretch_table(unique, n, cfg, classes)
    truth = stretch_table(true_unique, n, cfg, classes)

    OUT.mkdir(exist_ok=True)
    pred.assign(true_score=truth["score"]).to_csv(OUT / "stretch_scores.csv", index=False)
    summary, plans = compare(pred, truth, budget)
    summary.to_csv(OUT / "plan_comparison.csv", index=False)
    pd.concat([compare(pred, truth, int(budget * m))[0] for m in (0.5, 1, 2, 4)]).to_csv(
        OUT / "budget_sensitivity.csv", index=False)
    for name, ids in plans.items():
        pred.iloc[sorted(ids)].to_csv(OUT / f"repair_list_{name}.csv", index=False)

    km = pred["stretch"] * cfg["stretch_length_m"] / 1000
    chosen = set(plans["optimised"])
    colours = ["tab:red" if i in chosen else "0.7" for i in range(n)]
    fig, axes = plt.subplots(2, 1, figsize=(14, 6), sharex=True)
    width = cfg["stretch_length_m"] / 1000
    axes[0].bar(km, pred["score"], width=width, color=colours, align="edge")
    axes[0].set_title("Predicted stretch score (red = selected for repair)")
    axes[1].bar(km, truth["score"], width=width, color=colours, align="edge")
    axes[1].set_title("True stretch score from labels (same stretches in red)")
    axes[1].set_xlabel("Chainage (km)")
    plt.tight_layout()
    plt.savefig(OUT / "stretch_chart.png", dpi=180)

    print(f"Frames: {len(files)} | stretches: {n}")
    print(f"Detections: {len(detections)} -> unique: {len(unique)}")
    print(summary.to_string(index=False))
    total = int(pred["cost"].iloc[plans["optimised"]].sum())
    print(f"Optimised repair list total cost: {cfg['currency']} {total:,} of {budget:,}")


if __name__ == "__main__":
    main()
