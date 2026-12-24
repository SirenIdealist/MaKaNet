"""Convert normalized detector outputs into full-image pixel paths."""

from __future__ import annotations

import cv2
import numpy as np

if __package__:
    from .mask_kpt_tcsp import TOPOLOGY, hard_mask_to_soft_mask, process_one_detection
    from .skeleton_metrics import BRANCHES, Unscorable
else:  # The standalone CLI does not need the training environment.
    from mask_kpt_tcsp import TOPOLOGY, hard_mask_to_soft_mask, process_one_detection
    from skeleton_metrics import BRANCHES, Unscorable


def trace_ridges(ridge, origin=(0, 0)):
    """Visit each undirected 8-neighbor edge once, including closed loops."""
    pixels = set(map(tuple, (np.argwhere(ridge)[:, ::-1] + origin).tolist()))
    adj = {p: [] for p in pixels}
    for x, y in pixels:
        for dx, dy in ((0, 1), (1, -1), (1, 0), (1, 1)):
            q = x + dx, y + dy
            if q in pixels:
                adj[x, y].append(q)
                adj[q].append((x, y))
    visited, paths = set(), []
    # Start at endpoints and junctions first. Degree-two starts cover cycles.
    for p in sorted(pixels, key=lambda k: (len(adj[k]) == 2, k)):
        for q in sorted(adj[p]):
            if (p, q) in visited:
                continue
            path = [p]
            u, v = p, q
            while (u, v) not in visited:
                visited.update(((u, v), (v, u)))
                path.append(v)
                if len(adj[v]) != 2:
                    break
                a, b = adj[v]
                u, v = v, b if a == u else a
            paths.append(path)
    return [{"label": "ridge", "points": p} for p in sorted(paths)]


def _xy(det, key, wh):
    field = det.get(key) or {}
    if len(field.get("x", [])) != len(field.get("y", [])):
        raise Unscorable(f"unequal x/y lengths in {key}")
    xy = np.column_stack([field.get(c, []) for c in "xy"]).astype(float)
    if not np.isfinite(xy).all():
        raise Unscorable(f"nonfinite {key}")
    return xy * wh


def keypoints(det, wh, box):
    xy = _xy(det, "keypoints", wh)
    if xy.shape != (5, 2):
        raise Unscorable("expected five xy keypoints")
    visibility = np.asarray(det["keypoints"].get("visible", np.ones(len(xy))), float)
    if visibility.shape != (5,) or not np.isfinite(visibility).all():
        raise Unscorable("invalid keypoint visibility")
    missing = (visibility <= 0) | np.all(xy == 0, axis=1)
    kp = np.clip(xy.astype(int), box[:2].astype(int), box[2:].astype(int) - 1)
    kp[missing] = -1  # Never turn an absent junction into the top-left crop pixel.
    return kp


def build_paths(method, det, wh, box):
    """Reconstruct a workflow from one detection. wh is (width, height)."""
    x1, y1, x2, y2 = box.astype(int)
    if x2 <= x1 or y2 <= y1:
        raise Unscorable("empty integer crop")
    if method != "mask-only":
        kp = keypoints(det, wh, box)
    if method != "kpt-only":
        poly = _xy(det, "segments", wh)
        if len(poly) < 3:
            raise Unscorable("missing mask polygon")
    if method == "mask-only":
        try:
            from skimage.morphology import medial_axis
        except ImportError as exc:
            raise ImportError("Rebuilding masks requires scikit-image>=0.22") from exc
        mask = np.zeros((y2 - y1, x2 - x1), np.uint8)
        # The archived ridge extractor clips vertices before rasterization.
        local = np.clip(poly - [x1, y1], 0, [x2 - x1 - 1, y2 - y1 - 1])
        cv2.fillPoly(mask, [local.astype(np.int32)], 1)
        binary = hard_mask_to_soft_mask(mask, sigma=2.0) >= 0.5
        return trace_ridges(medial_axis(binary, rng=0), (x1, y1))
    if method == "kpt-only":
        lines = [kp[[i, j]] for i, j in TOPOLOGY]
    elif method == "mask-kpt":
        # Reuse the project's TCSP implementation and restore global coordinates.
        out = process_one_detection(det, int(wh[1]), int(wh[0]), None, blur_sigma=2.0, soft_threshold=0.5)
        lines = [np.asarray(p) + [x1, y1] for p in out["skeleton_paths"]]
    else:
        raise ValueError(f"unknown workflow {method}")
    return [
        {"label": label, "points": path}
        for label, path, (i, j) in zip(BRANCHES.values(), lines, TOPOLOGY)
        if kp[i, 0] >= 0 and kp[j, 0] >= 0
    ]


def ridge_components(paths, wh, *, strict=True):
    """Count 8-connected components. Rasterize each polyline separately for subpixel data."""
    pixels = []
    for p in paths:
        if p["label"] != "ridge":
            raise Unscorable("expected unlabeled ridge paths")
        if len(p["points"]) < 2:
            continue
        xy = np.asarray(p["points"], float)
        if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
            raise Unscorable("invalid ridge coordinates")
        if np.any(xy < 0) or np.any(xy >= wh):
            raise Unscorable("ridge coordinates outside image")
        if strict and (np.any(xy != np.floor(xy)) or np.any(np.abs(np.diff(xy, axis=0)) > 1)):
            raise Unscorable("expected in-image 8-neighbor ridge pixels")
        if np.any(xy != xy[0]):
            pixels.append(np.minimum(np.rint(xy), np.asarray(wh) - 1).astype(np.int32))
    if not pixels:
        return 0
    points = np.concatenate(pixels)
    origin = points.min(axis=0)
    raster = np.zeros(tuple((points.max(axis=0) - origin + 1)[::-1]), np.uint8)
    cv2.polylines(raster, [p - origin for p in pixels], False, 1, thickness=1)
    return cv2.connectedComponents(raster, connectivity=8)[0] - 1


def chords(paths):
    """Connect exactly the stored TCSP endpoints, including subpixel coordinates."""
    return [
        {"label": path["label"], "points": [path["points"][0], path["points"][-1]]}
        for path in paths
        if len(path["points"]) >= 2
    ]
