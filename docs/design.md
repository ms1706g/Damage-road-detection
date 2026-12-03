# Design note: filming the same road every month (Task 4)

Assumption: the same road is filmed every month, with a GPS or chainage tag per
frame. Without a position tag, none of the steps below work.

## 1. Align frames across months
- Give every frame a position along the road (GPS snapped to the road, or
  chainage). Group frames into the same 100 m stretches every month, so a
  stretch has one ID over time.
- Fix the camera setup (height, angle, speed) as far as possible. If it
  changes, re-estimate positions, because our position estimate depends on
  camera geometry.
- Merge the same damage seen in consecutive frames within one month (as in
  the repair plan), so one pothole counts once.

## 2. Track which stretches get worse fastest
- Keep one table: stretch ID x month -> damage score (severity weight x
  confidence, summed, as in the repair plan) and damage counts per class.
- For each stretch, fit a simple trend (slope of score over the last 6-12
  months) and rank stretches by slope, not only by current score. A stretch
  with a small score but a steep slope can be fixed cheaply now.
- Use a robust measure (median of recent months, or a Theil-Sen slope) so one
  noisy month does not look like a trend. Report the uncertainty: with recall
  about 0.2, a change of a few detections can be noise.
- Feed the slope into the repair plan: plan on expected damage next month,
  not only on today's.
- Compare months only under similar conditions (season, rain, time of day),
  or normalise, so a weather change is not read as a damage change.

## 3. Catch the detector's mistakes
Rule of thumb: our detector misses most damage (recall about 0.2), so a
"disappearance" is more likely a miss than a repair. Flag first, decide later.

- **Unexpected disappearance:** damage that is present for months and
  disappears without a repair record, or a pothole that vanishes and returns,
  is a likely missed detection. Send it to a human.
- **Unexpected appearance:** a large score jump in one month in one stretch
  (a new "damaged" stretch with no neighbours changing) may be a false
  positive from lighting, rain, shadows or a different camera. Review these.
- **Repairs:** after a stretch is repaired, its score should drop and stay
  low. If it stays high, either the repair failed or the detector is
  wrong. Both are worth a look.
- **Cross-month vote:** a damage seen in 1 of 3 months at the same position
  is less trusted than one seen in 3 of 3. Use this to lower the confidence of
  one-off detections.
- **Thresholds are assumptions:** for example, flag a stretch when its score
  changes by more than twice its own month-to-month spread. These values must
  be tuned on real monthly data, which we do not have.
- **Human review loop:** inspectors check a small sample of flagged stretches
  each month. Their answers become new labels (more target labels, chosen
  where the model is least sure) and are used to re-check and retrain the
  detector. Track precision of the sample over time.

## 4. Use the monthly images as free unlabelled data
- Every month brings thousands of new unlabelled images of the same road. In
  Task 2 we used unlabelled pool images for selection and for pseudo-labels.
  The monthly repeat allows a stricter filter: keep a pseudo-label only if the
  same damage appears at the same position in two or more months, not just if
  one image has confidence 0.6 or higher.
- In our experiment, pseudo-labels from single-image confidence gave mAP
  0.134 vs 0.128, within noise, and they contained only 4 D10 boxes. Rare
  classes need human labels, not pseudo-labels.
- Pseudo-labels come from the model's own predictions, so its mistakes can be
  learned back (confirmation bias). The human review loop above is the check.

## 5. Limits
- Our test set has no real time dimension, so none of this is tested here.
  It is a design, not a result.
- Position tags are the weakest link. GPS drift of 20 to 30 m would move
  damage between stretches and create false "appearances" and
  "disappearances".
- Weather, season and camera changes can look like damage change.