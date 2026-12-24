"""Pixel-space skeleton sampling and normalized distances for MaKaNet."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.spatial import cKDTree

BRANCHES = {
    "jp_st": "join_point-stem_top",
    "jp_sb": "join_point-stem_bottom",
    "jp_pt": "join_point-peduncle_top",
    "pt_pb": "peduncle_top-peduncle_bottom",
}
PER_BRANCH = 1000
TOTAL = PER_BRANCH * len(BRANCHES)


class Unscorable(ValueError):
    """A detection was matched, but its skeleton has no valid score."""


def _points(points):
    p = np.asarray(points, dtype=float)
    if p.ndim != 2 or p.shape[1] != 2 or not len(p) or not np.isfinite(p).all():
        raise Unscorable("expected nonempty finite xy points")
    return p


def semantic_paths(paths, *, allow_partial=False):
    """Orient each edge consistently, including the reversed upper stem in GT."""
    by_label = {}
    seen = set()
    for path in paths:
        label = path["label"]
        reverse = label == "stem_top-join_point"
        if reverse:
            label = BRANCHES["jp_st"]
        if label in seen or label not in BRANCHES.values():
            raise Unscorable(f"duplicate or unknown branch {label}")
        seen.add(label)
        if allow_partial and not len(path["points"]):
            continue
        xy = _points(path["points"])
        if reverse:
            xy = xy[::-1]
        if np.array_equal(xy[0], xy[-1]):
            if allow_partial and np.all(xy == xy[0]):
                continue
            raise Unscorable(f"degenerate branch {label}")
        by_label[label] = xy
    if not by_label:
        raise Unscorable("no usable semantic branches")
    if not allow_partial and set(by_label) != set(BRANCHES.values()):
        raise Unscorable("expected four distinct semantic branches")
    return {key: by_label[label] for key, label in BRANCHES.items() if label in by_label}


def sample_branch(points, n=PER_BRANCH):
    """Sample n evenly spaced points, including both endpoints of a polyline."""
    p = _points(points)
    arc = np.r_[0.0, np.linalg.norm(np.diff(p, axis=0), axis=1).cumsum()]
    if arc[-1] <= 0 or n < 2:
        raise Unscorable("a branch needs positive length and at least two samples")
    at = np.linspace(0, arc[-1], n)
    return np.column_stack([np.interp(at, arc, coord) for coord in p.T])


def sample_semantic(lines):
    """Use the whole budget on available edges, but keep per-edge scores at 1,000."""
    if not lines:
        raise Unscorable("no usable semantic branches")
    branches = {k: sample_branch(p) for k, p in lines.items()}
    if len(lines) == len(BRANCHES):
        return np.concatenate(list(branches.values())), branches
    n, remainder = divmod(TOTAL, len(lines))
    whole = [sample_branch(p, n + (i < remainder)) for i, p in enumerate(lines.values())]
    return np.concatenate(whole), branches


def sample_ridges(paths, n=TOTAL):
    """Return length-weighted midpoint samples from a sequence of xy polylines.

    Cumulative length spans all ridges. Each interpolation uses only endpoints
    of a real edge within a single path, even at component boundaries.
    """
    if n <= 0:
        raise ValueError("sample count must be positive")
    paths = [_points(p) for p in paths if len(p) >= 2]
    if not paths:
        raise Unscorable("empty ridge set")
    starts = np.concatenate([p[:-1] for p in paths])
    steps = np.concatenate([np.diff(p, axis=0) for p in paths])
    lengths = np.linalg.norm(steps, axis=1)
    arc = np.r_[0.0, lengths.cumsum()]
    if arc[-1] <= 0:
        raise Unscorable("zero total ridge length")
    at = (np.arange(n) + 0.5) * arc[-1] / n
    edge = np.searchsorted(arc, at, side="right") - 1
    fraction = (at - arc[edge]) / lengths[edge]
    return starts[edge] + fraction[:, None] * steps[edge]


class Distances(NamedTuple):
    """Raw distances are in pixels. Indices address the opposite point set."""

    gt_to_pred: np.ndarray
    pred_to_gt: np.ndarray
    pred_index: np.ndarray
    gt_index: np.ndarray


def nearest_neighbors(gt, pred):
    """Run independent Euclidean queries. Nearest neighbors may be reused."""
    gt, pred = _points(gt), _points(pred)
    a, pi = cKDTree(pred).query(gt, k=1)
    b, gi = cKDTree(gt).query(pred, k=1)
    return Distances(a, b, pi, gi)


def normalized_scores(distances, d_gt, d_pred):
    """Normalize the two means separately. Pool raw distances before P95."""
    if not np.isfinite([d_gt, d_pred]).all() or min(d_gt, d_pred) <= 0:
        raise ValueError("box diagonals must be finite and positive")
    a, b = distances.gt_to_pred, distances.pred_to_gt
    ag, bp = float(a.mean()), float(b.mean())
    p95 = float(np.percentile(np.concatenate([a, b]), 95))
    return {
        "MHD": float(0.5 * (ag / d_gt + bp / d_pred)),
        "HD95": float(p95 / d_gt),
        "mean_gt_to_pred_px": ag,
        "mean_pred_to_gt_px": bp,
        "pooled_p95_px": p95,
    }


def score_points(gt, pred, d_gt, d_pred):
    """Score two already sampled point sets with full-instance box diagonals."""
    return normalized_scores(nearest_neighbors(gt, pred), d_gt, d_pred)
