"""Match predicted issues to ground-truth notes: time window → semantic judge → one-to-one (Hungarian on |Δt|)."""

import numpy as np
from scipy.optimize import linear_sum_assignment

WINDOW = 2.0
STORY_WINDOW = 5.0
JUDGE_SCHEMA = {"type": "object", "properties": {"same": {"type": "boolean"}}, "required": ["same"]}


def llm_judge(pred: dict, gt: dict) -> bool:
    from reviewer.vlm import client

    q = (f"Note A: {pred['description']}\nNote B: {gt['description']}\n"
         "Do these two review notes describe the same problem in a video (same kind of issue, same thing affected)? "
         'Answer JSON {"same": bool}.')  # fmt: skip
    return bool(client.ask(q, [], JUDGE_SCHEMA).get("same", False))


def same_problem(pred: dict, gt: dict, judge=llm_judge) -> bool:
    if pred.get("subtype") and pred.get("subtype") == gt.get("subtype"):
        return True  # same fine-grained label at the same moment — no need to ask
    return judge(pred, gt)


def match(preds: list[dict], gts: list[dict], judge=llm_judge) -> list[tuple[int, int, float]]:
    """→ [(pred_idx, gt_idx, |Δt|)], one-to-one."""
    if not preds or not gts:
        return []
    big = 1e6
    cost = np.full((len(preds), len(gts)), big)
    for i, p in enumerate(preds):
        for j, g in enumerate(gts):
            w = STORY_WINDOW if "Story" in (p["category"], g["category"]) else WINDOW
            dt = abs(p["timecode"] - g["t"])
            if dt <= w and same_problem(p, g, judge):
                cost[i, j] = dt
    rows, cols = linear_sum_assignment(cost)
    return [(int(i), int(j), float(cost[i, j])) for i, j in zip(rows, cols, strict=True) if cost[i, j] < big]


def metrics(preds: list[dict], gts: list[dict], pairs: list[tuple[int, int, float]]) -> dict:
    dts = [d for _, _, d in pairs]
    m = {
        "n_pred": len(preds), "n_gt": len(gts), "matched": len(pairs),
        "recall": len(pairs) / len(gts) if gts else None,
        "precision": len(pairs) / len(preds) if preds else None,
        "median_dt": float(np.median(dts)) if dts else None,
        "p90_dt": float(np.percentile(dts, 90)) if dts else None,
        "category_acc": (sum(preds[i]["category"] == gts[j]["category"] for i, j, _ in pairs) / len(pairs))
        if pairs else None,
    }  # fmt: skip
    r, p = m["recall"] or 0, m["precision"] or 0
    m["f1"] = 2 * r * p / (r + p) if r + p else 0.0
    return m
