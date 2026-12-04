# Road Damage Detection in an Unseen Country (RDD2022, Case 2)

Train a detector on six countries, test it on a seventh (India) with no Indian
training data, then see how much 25 / 50 / 100 labelled Indian images help, and
finally turn detections into a budget-constrained repair plan.

**Target country:** India (assumed). Panel did not assign a country or costs.
India and the values in `configs/costs.yaml` are my assumptions, and each can be
replaced by editing one config file.
**Source countries:** Japan, Czech, Norway, United States, China (MotorBike), China (Drone)
**Classes:** D00 longitudinal crack, D10 transverse crack, D20 alligator crack, D40 pothole
**Model:** Ultralytics YOLO26s, 640 px input
**Label budgets:** 0, 25, 50, 100 images
**Assumed monthly repair budget:** INR 1,000,000 (illustrative, see Limitations)

## Run it

Needs a Kaggle notebook with GPU T4 x2, Internet On, and the dataset
`aliabdelmenam/rdd-2022` attached (paths in the code are Kaggle paths).

```bash
pip install -r requirements.txt
python src/run_all.py
```

Outputs are written to `outputs/`. Total runtime is about 2.5 hours on 2x T4
(baseline training about 1.5 h, few-label runs and repair plan about 50 min).
`run_all.py` includes training; if weights already exist, run the later steps
individually (see the `STEPS` list in `src/run_all.py`).

The pseudo-label experiment (see Task 2) is an optional extra and is not part of
`run_all.py`. It is run separately with `python src/finetune_pseudo.py` after the
pseudo-labels have been generated.

## Data

- Source: Kaggle `aliabdelmenam/rdd-2022` (YOLO labels). Its own train/val/test
  split is ignored; we build our own. Check the dataset page for its licence
  and keep the attribution if you redistribute derived data.
- **Class mapping check:** in this copy, class id 3 is an extra class and id 4
  is the pothole. We found this because box counts did not match the RDD2022
  paper. After mapping ids 0, 1, 2, 4 to D00, D10, D20, D40 the counts match.
  `prepare_data.py` re-checks this on every run and stops if they differ.
- At most 2,250 images per source country (about 15% without damage), resized
  to 640 px so training fits the time limit.

### Splits and leakage protection

| Split | Content | Images |
|---|---|---|
| source_train | 90% of sampled source images | 11,147 |
| source_val | 10% of sampled source images | 1,239 |
| target_pool | first 70% of India (file-name order), labels hidden | 5,394 |
| target_test | last 30% of India, used only for scoring | 2,312 |

The test set has 2,068 boxes, and 1,342 of its 2,312 images (58%) contain no
damage.

- No India image is used to train or tune the baseline.
- The baseline is selected on source validation, never on India.
- Pool labels are stored outside the dataset folder. Only the selected
  images are copied with labels (that is the label budget).
- `prepare_data.py` asserts: no India image in source, pool and test do not
  overlap, pool labels are not exposed. We also re-checked this on the
  finished splits (all overlaps 0).

## Method

1. **Zero-shot baseline.** YOLO26s trained on the source countries only.
   Recipe: `epochs=30, time=1.5 h, patience=8, seed=42`. Ultralytics rescaled
   the epoch count to fit the time limit, and the run used 52 epochs.
2. **Few labels.** Images are chosen from the pool *without labels*: first by
   model uncertainty (detections near confidence 0.5), then by diversity
   (farthest-point selection on a colour histogram). Budgets 25/50/100 are
   nested. Fine-tuning mixes the chosen images with 800 source images
   (replay) so the model does not forget. This is compared with 100 randomly
   chosen images.
3. **Pseudo-labels (extra experiment).** The 100-label model predicts on the
   unlabelled pool; confident detections (confidence 0.6 or higher) become
   training labels for a further short fine-tune. Only pool images are used,
   never the test set.
4. **Repair plan.** Test images are treated as one continuous road in
   file-name order, frames 20 m apart, grouped into 100 m stretches (463
   stretches). Position along the road is estimated from box position
   (flat-road assumption). The same damage seen in consecutive frames is
   merged. Stretch score = sum of severity weight x confidence (detections
   with confidence 0.2 or higher). A knapsack picks stretches under the
   budget. It is compared with a worst-first plan. **Both plans are judged
   against the true labels.**
5. **Design note:** `docs/design.md` (filming the same road every month:
   tracking the fastest-worsening stretches and catching detector mistakes).

## Results

All numbers are on the India test set unless stated. Single run, seed 42.
We re-evaluated the zero-shot model and the four label-budget models separately
from their weights and got the same numbers as `outputs/results.csv`. The
pseudo-label model was scored once with `src/evaluate.py`.

### Task 1: zero-shot generalisation (mAP@0.5)

| Model | All | D00 | D10 | D20 | D40 |
|---|---|---|---|---|---|
| Source validation (reference) | 0.611 | 0.607 | 0.591 | 0.701 | 0.546 |
| Zero-shot India | 0.084 | 0.058 | 0.006 | 0.145 | 0.125 |

mAP drops from 0.611 on the source countries to 0.084 on India: a large domain
shift.

**Which classes suffer most and why.** D10 (transverse cracks) is close to
zero for every model. India has only 68 D10 boxes in total, so there are few
examples to learn from and the score is very noisy. D00 is also weak (0.058).
Our reading, not tested here, is that thin cracks are easy to confuse with
road markings, shadows and surface texture, and that these look different from
country to country. D20 and D40 (the classes with most Indian examples:
2,021 and 3,187 boxes) are the best zero-shot classes.

### Task 2: label budget (mAP@0.5)

| Model | All | D00 | D10 | D20 | D40 |
|---|---|---|---|---|---|
| Zero-shot (0 labels) | 0.084 | 0.058 | 0.006 | 0.145 | 0.125 |
| + 25 labels (uncertainty + diversity) | 0.089 | 0.066 | 0.011 | 0.163 | 0.117 |
| + 50 labels | 0.115 | 0.092 | 0.007 | 0.225 | 0.137 |
| + 100 labels | 0.128 | 0.077 | 0.003 | 0.260 | 0.172 |
| + 100 random labels | 0.121 | 0.070 | 0.003 | 0.266 | 0.145 |
| + 100 labels + pseudo-labels (852 pool images, conf 0.6) | 0.134 | 0.063 | 0.003 | 0.287 | 0.183 |

Plot: `outputs/label_count_plot.png` (0, 25, 50, 100 labels; the pseudo-label
row is an extra experiment and is not on the plot).

- 25 labels barely help (+0.005). 100 labels raise mAP from 0.084 to 0.128
  (+4.4 points, about 53% relative).
- D20 and D40 gain most (D20 0.145 to 0.260, D40 0.125 to 0.172). D10 does not
  improve.
- Uncertainty + diversity (0.128) vs random (0.121): the difference is 0.007
  from a single run, so **we cannot claim one is better.**

**Pseudo-labelling (extra experiment).** The 100-label model predicted on the
unlabelled pool (5,294 images, confidence 0.6 or higher). 852 images were kept,
with 1,022 boxes: D00 61, D10 4, D20 551, D40 406. A further 10-epoch
fine-tune on these gave mAP 0.134 vs 0.128 (+0.006). This is within the noise
of a single run, so we do not claim it helps. D20 and D40 rose, D00 fell, D10
is unchanged (only 4 pseudo-boxes). Source-validation mAP of this model is
0.518 (baseline 0.611), so some forgetting of the source countries is possible.
Only pool images were used, never the test set, and this model was scored once.
The repair plan and the other results use the 100-label model, not this one.

### Precision and recall

| Model | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| Zero-shot | 0.226 | 0.130 | 0.084 | 0.034 |
| 25 labels | 0.152 | 0.177 | 0.089 | 0.033 |
| 50 labels | 0.227 | 0.152 | 0.115 | 0.044 |
| 100 labels (smart) | 0.205 | 0.185 | 0.128 | 0.048 |
| 100 labels (random) | 0.187 | 0.210 | 0.121 | 0.044 |

Precision and recall are the Ultralytics values (all classes, at its best-F1
confidence). Fine-tuning mainly raises recall (0.130 to about 0.19-0.21);
precision stays around 0.2, so most detections are still wrong. Smart
selection has higher precision, random selection has higher recall; the two
trade off differently and have about equal mAP. More detail:
`outputs/metrics_detail.csv`. Examples: `outputs/prediction_examples.jpg`.

### Task 3: repair plan (assumed budget INR 1,000,000)

Plans are built from predicted damage and judged against the true labels.

| Plan | Stretches | Planned cost | True cost | True damage score | Share of all true damage |
|---|---|---|---|---|---|
| Optimised (knapsack) | 39 | 1,000,000 | 2,293,000 | 728 | 11.7% |
| Worst-first | 9 | 998,000 | 922,000 | 306 | 4.9% |

The optimised plan covers more true damage, but only because it spends more:
its true cost is 2.29x the budget. The detector misses damage (recall about
0.19), so the optimiser underestimates the cost of the stretches it picks.
Worst-first stays within the budget (0.92x).

Per 1,000 INR of true cost the two plans are about equal (optimised 0.317,
worst-first 0.332). Over budgets from 0.5x to 4x
(`outputs/budget_sensitivity.csv`)(`outputs/budget_sensitivity.csv`) worst-first is slightly ahead or equal at
every budget (damage score per 1,000 INR of true cost, worst-first vs optimised:
0.343 vs 0.317 at 0.5x, 0.332 vs 0.317 at 1x, 0.327 vs 0.322 at 2x, 0.312 vs
0.311 at 4x). **We do not claim the optimiser is better.** It looks cheaper only
because the detector misses damage.

Chart: `outputs/stretch_chart.png` (predicted and true stretch score along the
road, selected stretches in red). Plans: `outputs/repair_list_optimised.csv`,
`outputs/repair_list_worst_first.csv`, `outputs/plan_comparison.csv`.

### Task 4: monthly design

See `docs/design.md`. It is a design, not a tested result: the test set has no
real time dimension.

## Assumptions and limitations

- Panel did not assign a country or costs. India, the unit costs, severity
  weights and the INR 1,000,000 budget in `configs/` are my assumptions.
- Single run, seed 42. Differences of about 0.01 mAP (smart vs random,
  pseudo-labels) are within run-to-run noise.
- Random selection was run only at 100 labels, not at 25 and 50.
- Recall is about 0.19 after 100 labels, so the plan underestimates true cost
  (2.29x the budget for the optimised plan).
- Stretch positions come from frame order, 20 m spacing and a flat-road
  assumption. They are not surveyed positions.
- Images where the model detects nothing (above confidence 0.05) get
  uncertainty score 0 and are never selected for labelling. Diversity uses
  colour only.
- The baseline trained for 52 epochs within a 1.5 h limit.
- Why thin cracks (D00, D10) fail is my reading and was not tested.

## AI tools used

Claude (Anthropic) helped with planning, code and the slides. See `AI_USAGE.md`.

## Layout

```
configs/    country.yaml, costs.yaml (assumed values)
docs/       design.md (Task 4)
outputs/    results.csv, metrics_detail.csv, plan and stretch files, plots
splits/     image lists for source_train, source_val, target_pool, target_test, selections
src/        prepare_data.py, train_baseline.py, evaluate.py, select_images.py,
            run_fewshot.py, finetune.py, finetune_pseudo.py, repair_plan.py,
            planning.py, metrics.py, metrics_report.py, data_utils.py, run_all.py
```
