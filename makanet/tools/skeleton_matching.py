"""Detection filtering and one-to-one matching in a single image."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

if __package__:
    from .skeleton_data import TARGET
else:
    from skeleton_data import TARGET

BOX_KEYS = ("x1", "y1", "x2", "y2")


def pairwise_iou(pred_boxes, gt_boxes):
    """Compute pairwise IoU for continuous xyxy boxes in pixel space."""
    if not len(pred_boxes) or not len(gt_boxes):
        return np.empty((len(pred_boxes), len(gt_boxes)))
    pred, gt = np.asarray(pred_boxes, float), np.asarray(gt_boxes, float)
    for b in (pred, gt):
        if b.ndim != 2 or b.shape[1] != 4 or not np.isfinite(b).all() or np.any(b[:, 2:] <= b[:, :2]):
            raise ValueError("expected finite positive-area xyxy boxes")
    lo = np.maximum(pred[:, None, :2], gt[None, :, :2])
    hi = np.minimum(pred[:, None, 2:], gt[None, :, 2:])
    inter = np.maximum(hi - lo, 0).prod(2)
    area_p = (pred[:, 2:] - pred[:, :2]).prod(1)
    area_g = (gt[:, 2:] - gt[:, :2]).prod(1)
    return inter / (area_p[:, None] + area_g[None, :] - inter)


def assign(iou, threshold):
    """Maximize match count, then summed overlap, independent of the skeletons."""
    if not 0 <= threshold <= 1:
        raise ValueError("IoU must be between 0 and 1")
    if iou.size == 0:
        return {}
    # One additional valid pair outweighs any possible change in summed IoU.
    weights = np.where(iou >= threshold, min(iou.shape) + 1 + iou, 0.0)
    rows, cols = linear_sum_assignment(-weights)
    return {int(j): (int(i), float(iou[i, j])) for i, j in zip(rows, cols) if weights[i, j]}


def match_boxes(pred_boxes, gt_boxes, threshold=0.5):
    """Map GT index to (pred index, IoU) within one image and class."""
    return assign(pairwise_iou(pred_boxes, gt_boxes), threshold)


def _candidates(flow, wh, conf, counts):
    detections = flow["detections"]
    cached = {}
    for skel in flow.get("skeletons", []):
        i = skel["detection_index"]
        if type(i) is not int or i in cached or not 0 <= i < len(detections):
            raise ValueError(f"invalid or duplicate detection_index {i}")
        cached[i] = skel
    kept, rejected = [], []
    for i, det in enumerate(detections):
        if det["class"] != 0 or det.get("name", TARGET) != TARGET:
            continue
        # Missing entries in an exported skeleton list represent missing results.
        # A detections-only input (no skeletons key) asks the evaluator to rebuild.
        skel = cached.get(i, {} if "skeletons" in flow else None)
        if skel and skel.get("status") not in (None, "ok", "below_threshold"):
            raise ValueError(f"unexpected skeleton status for detection {i}")
        if det.get("confidence") is not None:
            score = float(det["confidence"])
            if not 0 <= score <= 1:
                raise ValueError(f"invalid confidence at detection {i}")
            counts["numeric_confidence"] += 1
            retain = score >= conf
        else:
            status = skel.get("status") if skel else None
            if conf != 0.5 or status not in ("ok", "below_threshold"):
                raise ValueError("missing confidence requires archived ok/below_threshold and --conf 0.5")
            counts["archived_status"] += 1
            retain = status == "ok"
        # Legacy low-score entries can omit the box; they were never eligible.
        if not retain and not det.get("box"):
            continue
        box = np.array([det["box"][k] for k in BOX_KEYS], float)
        if not np.isfinite(box).all() or np.any(box < 0) or np.any(box > 1) or np.any(box[2:] <= box[:2]):
            raise ValueError(f"invalid normalized xyxy box at detection {i}")
        group = kept if retain else rejected
        group.append((i, det, box * np.tile(wh, 2), skel))
    counts["retained"] += len(kept)
    return kept, rejected


def match_frame(flow, wh, gt_boxes, conf, iou, counts):
    """Match retained predictions. Inspect discarded boxes only to diagnose misses."""
    kept, rejected = _candidates(flow, wh, conf, counts)
    overlaps = pairwise_iou([c[2] for c in kept], gt_boxes)
    pairs = assign(overlaps, iou)
    low = pairwise_iou([c[2] for c in rejected], gt_boxes)
    missed = {}
    for j in range(len(gt_boxes)):
        if j in pairs:
            continue
        if np.any(overlaps[:, j] >= iou):
            missed[j] = {"reason": "assignment_conflict"}
        elif np.any(low[:, j] >= iou):
            k = int(np.argmax(low[:, j]))
            index, det, _, _ = rejected[k]
            missed[j] = {
                "reason": "below_confidence",
                "rejected_index": index,
                "rejected_confidence": det.get("confidence"),
                "rejected_iou": float(low[k, j]),
            }
        else:
            missed[j] = {"reason": "no_eligible_box"}
    return kept, pairs, missed
