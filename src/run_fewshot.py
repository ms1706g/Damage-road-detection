"""Run every label budget, score it on the target test set, and plot the curve."""
import subprocess
import sys

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = "runs/baseline/weights/best.pt"
RUNS = [("smart", 25), ("smart", 50), ("smart", 100), ("random", 100)]


def plot():
    score = pd.read_csv("outputs/results.csv").set_index("tag")["mAP50"]
    done = [k for k in (25, 50, 100) if f"smart_{k}" in score]
    plt.figure(figsize=(7, 4.5))
    xs = [0] + done
    ys = [score["zero_shot"]] + [score[f"smart_{k}"] for k in done]
    plt.plot(xs, ys, marker="o", label="Uncertainty + diversity")
    for x, y in zip(xs, ys):
        plt.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center")
    if "random_100" in score:
        plt.scatter([100], [score["random_100"]], marker="s", color="tab:red",
                    label=f"Random 100 ({score['random_100']:.3f})")
    plt.xticks([0, 25, 50, 100])
    plt.xlabel("Labelled target images")
    plt.ylabel("mAP@0.5 on target test set")
    plt.title("Effect of a few target labels")
    plt.grid(alpha=0.3)
    plt.margins(y=0.15)
    plt.legend()
    plt.tight_layout()
    plt.savefig("outputs/label_count_plot.png", dpi=200)
    plt.close()


for strategy, k in RUNS:
    print(f"\n===== {strategy} {k} =====", flush=True)
    subprocess.run([sys.executable, "src/finetune.py", BASE, strategy, str(k)], check=True)
    weights = f"/kaggle/working/runs/ft_{strategy}_{k}/weights/last.pt"
    subprocess.run([sys.executable, "src/evaluate.py", weights, f"{strategy}_{k}"], check=True)
    plot()
print("DONE: outputs/label_count_plot.png")
