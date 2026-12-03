"""Road geometry, de-duplication, stretch scoring and budget selection."""
import math

import pandas as pd

CAM_HEIGHT_M, FOCAL, HORIZON = 1.3, 1.0, 0.45   # assumed camera geometry
SAME_ALONG_M, SAME_ACROSS_M = 5.0, 1.5          # duplicate tolerance


def locate(frame, cls, conf, x, y, h, spacing):
    """Flat-road estimate: box bottom -> metres ahead, box centre -> metres sideways."""
    ahead = min(CAM_HEIGHT_M * FOCAL / max(y + h / 2 - HORIZON, 0.02), 40.0)
    return {"frame": frame, "cls": cls, "conf": conf,
            "along": frame * spacing + ahead, "across": (x - 0.5) * ahead / FOCAL}


def remove_duplicates(found):
    """Merge a damage seen again in the next frame at about the same road position."""
    unique = []
    for d in sorted(found, key=lambda d: (d["frame"], -d["conf"])):
        for u in unique:
            if (u["cls"] == d["cls"] and d["frame"] - u["last"] == 1
                    and abs(d["along"] - u["along"]) <= SAME_ALONG_M
                    and abs(d["across"] - u["across"]) <= SAME_ACROSS_M):
                u["last"], u["conf"] = d["frame"], max(u["conf"], d["conf"])
                break
        else:
            unique.append({**d, "last": d["frame"]})
    return unique


def stretch_table(damages, n_stretches, cfg, classes):
    length = cfg["stretch_length_m"]
    rows = []
    for s in range(n_stretches):
        start = s * length
        end = start + length
        rows.append({"stretch": s, "from": f"{start // 1000}+{start % 1000:03d}",
                     "to": f"{end // 1000}+{end % 1000:03d}",
                     **{c: 0 for c in classes}, "score": 0.0, "cost": 0})
    for d in damages:
        row = rows[min(int(d["along"] // length), n_stretches - 1)]
        name = classes[d["cls"]]
        row[name] += 1
        row["score"] += cfg["severity_weight"][name] * d["conf"]
        row["cost"] += cfg["cost_per_damage"][name]
    return pd.DataFrame(rows)


def knapsack(costs, values, budget):
    """0/1 knapsack: the set with the highest total value that fits the budget."""
    unit = math.gcd(budget, *costs) or 1
    cap = budget // unit
    best, taken = [0.0] * (cap + 1), []
    for cost, value in zip(costs, values):
        w, row = cost // unit, [False] * (cap + 1)
        for b in range(cap, w - 1, -1):
            if value > 0 and best[b - w] + value > best[b]:
                best[b], row[b] = best[b - w] + value, True
        taken.append(row)
    chosen, b = [], cap
    for i in range(len(costs) - 1, -1, -1):
        if taken[i][b]:
            chosen.append(i)
            b -= costs[i] // unit
    return chosen[::-1]


def worst_first(costs, values, budget):
    """Repair the highest score first, skipping stretches that no longer fit."""
    chosen, left = [], budget
    for i in sorted(range(len(values)), key=lambda i: -values[i]):
        if values[i] > 0 and costs[i] <= left:
            chosen.append(i)
            left -= costs[i]
    return chosen


def compare(pred, truth, budget):
    """Plan on predictions, then judge both plans against the true labels."""
    costs, scores = pred["cost"].tolist(), pred["score"].tolist()
    rows, plans = [], {}
    for name, method in (("optimised", knapsack), ("worst_first", worst_first)):
        ids = method(costs, scores, budget)
        plans[name] = ids
        rows.append({"plan": name, "budget": budget, "stretches": len(ids),
                     "cost": int(pred["cost"].iloc[ids].sum()),
                     "predicted_score": round(pred["score"].iloc[ids].sum(), 1),
                     "true_score": round(truth["score"].iloc[ids].sum(), 1),
                     "true_score_share": round(truth["score"].iloc[ids].sum()
                                               / max(truth["score"].sum(), 1), 4),
                     "true_cost": int(truth["cost"].iloc[ids].sum())})
    return pd.DataFrame(rows), plans
