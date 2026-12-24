"""Per-image and per-instance statistics, metric denominators, and CSV exports."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

if __package__:
    from . import skeleton_metrics as sm
else:
    import skeleton_metrics as sm

METRICS = ["MHD", "HD95"] + [f"{b}_{k}" for b in sm.BRANCHES for k in ("MHD", "HD95")]


def image_summary(image, method, rows, candidates, pairs):
    own = [r for r in rows if r["method"] == method]
    scored = [r for r in own if r["status"] == "scored"]
    return {
        "image": image,
        "method": method,
        "gt": len(own),
        "retained": len(candidates),
        "matched": len(pairs),
        "FN": len(own) - len(pairs),
        "FP": len(candidates) - len(pairs),
        "coverage": len(pairs) / len(own) if own else None,
        "scored": len(scored),
        "matched_unscored": len(pairs) - len(scored),
        "common": sum(r["common"] for r in scored),
        "MHD": float(np.mean([r["MHD"] for r in scored])) if scored else None,
        "HD95": float(np.mean([r["HD95"] for r in scored])) if scored else None,
    }


def summarize(rows, counts):
    """Average per-instance values. Keep the detection and geometry denominators distinct."""
    summaries, metrics = {}, []
    for method, count in counts.items():
        own = [r for r in rows if r["method"] == method]
        scored = [r for r in own if r["status"] == "scored"]
        common = [r for r in scored if r["common"]]
        fn = sum(r["status"] == "missed" for r in own)
        matched = len(own) - fn
        stats = {k: count[k] for k in ("numeric_confidence", "archived_status", "retained")}
        stats.update(
            gt=len(own),
            matched=matched,
            coverage=matched / len(own),
            FN=fn,
            FNR=fn / len(own),
            FP=count["retained"] - matched,
            scored=len(scored),
            matched_unscored=matched - len(scored),
        )
        if method == "mask-only":
            stats["disconnected_scored"] = sum(r["components"] > 1 for r in scored)
        else:
            stats["partial_scored"] = sum(r["branches"] < len(sm.BRANCHES) for r in scored)
        stats["miss_reasons"] = dict(Counter(r["reason"] for r in own if r["status"] == "missed"))
        summaries[method] = stats
        for subset, selected in (("own", scored), ("common", common)):
            result = {"subset": subset, "method": method, "n": len(selected)}
            for key in METRICS:
                vals = [r[key] for r in selected if key in r]
                result[key] = float(np.mean(vals)) if vals else None
            for branch in sm.BRANCHES:
                result[f"{branch}_n"] = sum(f"{branch}_MHD" in r for r in selected)
            metrics.append(result)
    return summaries, metrics


def _csv(path, fields, records):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def _trace_rows(gt, pred, nn):
    for direction, src, dst, indices, distances in (
        ("gt_to_pred", gt, pred, nn.pred_index, nn.gt_to_pred),
        ("pred_to_gt", pred, gt, nn.gt_index, nn.pred_to_gt),
    ):
        for i, (j, distance) in enumerate(zip(indices, distances)):
            yield {
                "direction": direction,
                "query_index": i,
                "x": src[i, 0],
                "y": src[i, 1],
                "neighbor_index": j,
                "neighbor_x": dst[j, 0],
                "neighbor_y": dst[j, 1],
                "distance_px": distance,
            }


def write_results(out, summary, rows):
    """Write metrics and audit rows without changing the input JSON or annotations."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _csv(out / "metrics.csv", list(summary["metrics"][0]), summary["metrics"])
    _csv(out / "images.csv", list(summary["per_image"][0]), summary["per_image"])
    _csv(
        out / "instances.csv",
        [
            "image",
            "group_id",
            "method",
            "source",
            "detection_index",
            "confidence",
            "iou",
            "status",
            "reason",
            "rejected_index",
            "rejected_confidence",
            "rejected_iou",
            "common",
            "path_source",
            "components",
            "branches",
            "missing_branches",
            "D_gt",
            "D_pred",
            "mean_gt_to_pred_px",
            "mean_pred_to_gt_px",
            "pooled_p95_px",
            *METRICS,
        ],
        rows,
    )


def write_trace(out, image, gid, method, gt, pred, nn):
    """Export both directed sets of nearest neighbors for one instance."""
    name = f"neighbors_{Path(image).stem}_{gid}_{method}.csv"
    _csv(
        out / name,
        [
            "direction",
            "query_index",
            "x",
            "y",
            "neighbor_index",
            "neighbor_x",
            "neighbor_y",
            "distance_px",
        ],
        _trace_rows(gt, pred, nn),
    )
