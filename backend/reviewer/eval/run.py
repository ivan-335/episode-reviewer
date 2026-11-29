"""Review every GT episode, match, write eval/runs/<ts>_<tag>/ (preds, matches, report.md, triage.json) and
append one row to eval/leaderboard.csv."""

import csv
import json
import subprocess
import time
from collections import defaultdict
from pathlib import Path

from reviewer.config import REPO, settings
from reviewer.eval.match import match, metrics

RUNS = REPO / "eval" / "runs"
BOARD = REPO / "eval" / "leaderboard.csv"


def git_sha() -> str:
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()  # fmt: skip
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "nogit"


def run(gt_dir: Path | None, tag: str, only: str | None = None, baseline_mode: bool = False) -> dict:
    from reviewer import baseline, pipeline
    from reviewer.vlm import client

    gt_dir = gt_dir or settings.data_dir / "gt"
    files = sorted(f for f in gt_dir.glob("*.json") if not only or only in f.stem)
    if not files:
        raise SystemExit(f"no GT files in {gt_dir}")
    out = RUNS / f"{time.strftime('%Y%m%d-%H%M')}_{git_sha()}_{tag}"
    out.mkdir(parents=True, exist_ok=True)
    rows, all_pred, all_gt, all_pairs, triage, timings = [], [], [], [], [], []
    per_cat = defaultdict(lambda: [0, 0])  # category → [matched gt, total gt]
    for f in files:
        gt = json.loads(f.read_text())
        t0 = time.perf_counter()
        calls0 = client.stats["calls"]
        try:
            res = (baseline.review if baseline_mode else pipeline.review)(Path(gt["video"]))
        except Exception as e:  # noqa: BLE001 — one broken episode shouldn't lose the whole run; it scores 0 preds
            print(f"{gt['episode']}: FAILED {e!r}")
            res = {"issues": [], "timing": {"error": str(e)[:200]}}
        secs = time.perf_counter() - t0
        preds, notes = res["issues"], gt["notes"]
        pairs = match(preds, notes)
        m = metrics(preds, notes, pairs) | {"episode": gt["episode"], "seconds": round(secs, 1),
                                            "vlm_calls": client.stats["calls"] - calls0}  # fmt: skip
        rows.append(m)
        timings.append(secs)
        matched_gt = {j for _, j, _ in pairs}
        matched_pred = {i for i, _, _ in pairs}
        for j, n in enumerate(notes):
            per_cat[n["category"]][1] += 1
            per_cat[n["category"]][0] += j in matched_gt
        triage += [{"episode": gt["episode"], **preds[i], "label": ""} for i in range(len(preds)) if i not in matched_pred]
        missed = [notes[j] for j in range(len(notes)) if j not in matched_gt]
        (out / f"{gt['episode']}.json").write_text(json.dumps(
            {"metrics": m, "pairs": [{"pred": preds[i], "gt": notes[j], "dt": d} for i, j, d in pairs],
             "missed": missed, "timing": res.get("timing")}, indent=2))  # fmt: skip
        off = len(all_pred), len(all_gt)
        all_pred += preds
        all_gt += notes
        all_pairs += [(i + off[0], j + off[1], d) for i, j, d in pairs]
        print(f"{gt['episode']}: recall {m['recall']:.2f} precision {m['precision'] or 0:.2f} "
              f"({m['matched']}/{m['n_gt']} gt, {m['n_pred']} pred) {secs:.0f}s")  # fmt: skip
    total = metrics(all_pred, all_gt, all_pairs)
    total["sec_per_episode"] = round(sum(timings) / len(timings), 1)
    (out / "triage.json").write_text(json.dumps(triage, indent=2))
    write_report(out, tag, total, rows, per_cat, baseline_mode)
    append_board(tag, total, per_cat, gt_dir.name, baseline_mode)
    print(f"TOTAL recall {total['recall']:.2f} precision {total['precision'] or 0:.2f} F1 {total['f1']:.2f} → {out}")
    return total


def fmt(v) -> str:
    return "–" if v is None else f"{v:.2f}" if isinstance(v, float) else str(v)


def write_report(out: Path, tag: str, total: dict, rows: list[dict], per_cat: dict, baseline_mode: bool) -> None:
    lines = [f"# Eval run `{tag}`{' (baseline B0)' if baseline_mode else ''}", "",
             "| episode | recall | precision | matched/gt | preds | median Δt | sec | VLM calls |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for m in rows + [total | {"episode": "**total**", "seconds": total["sec_per_episode"], "vlm_calls": ""}]:
        lines.append(f"| {m['episode']} | {fmt(m['recall'])} | {fmt(m['precision'])} | {m['matched']}/{m['n_gt']} | "
                     f"{m['n_pred']} | {fmt(m['median_dt'])} | {m.get('seconds', '')} | {m.get('vlm_calls', '')} |")  # fmt: skip
    lines += ["", "| category | recall |", "|---|---|"]
    lines += [f"| {c} | {a}/{b} = {a / b:.2f} |" for c, (a, b) in sorted(per_cat.items())]
    (out / "report.md").write_text("\n".join(lines) + "\n")


def append_board(tag: str, total: dict, per_cat: dict, gt_set: str, baseline_mode: bool) -> None:
    new = not BOARD.exists()
    BOARD.parent.mkdir(parents=True, exist_ok=True)
    with open(BOARD, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["date", "sha", "tag", "set", "system", "recall", "precision", "f1", "median_dt", "sec_per_ep",
                        "model", "per_category_recall"])  # fmt: skip
        w.writerow([time.strftime("%Y-%m-%d %H:%M"), git_sha(), tag, gt_set, "B0" if baseline_mode else "ours",
                    fmt(total["recall"]), fmt(total["precision"]), fmt(total["f1"]), fmt(total["median_dt"]),
                    total["sec_per_episode"], settings.vlm_model,
                    "; ".join(f"{c}={a}/{b}" for c, (a, b) in sorted(per_cat.items()))])  # fmt: skip
