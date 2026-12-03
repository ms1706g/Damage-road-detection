"""Run the whole pipeline: data -> baseline -> zero-shot -> few labels -> repair plan."""
import subprocess
import sys

BASE = "runs/baseline/weights/best.pt"
STEPS = [
    ["src/prepare_data.py"],
    ["src/train_baseline.py"],
    ["src/evaluate.py", BASE, "zero_shot"],
    ["src/evaluate.py", BASE, "source_val", "source_val"],
    ["src/select_images.py", BASE],
    ["src/run_fewshot.py"],
    ["src/repair_plan.py", "runs/ft_smart_100/weights/last.pt"],
    ["src/metrics_report.py"],
]
for step in STEPS:
    print("\n>>>", " ".join(step), flush=True)
    subprocess.run([sys.executable, *step], check=True)
print("\nAll done. See outputs/")

