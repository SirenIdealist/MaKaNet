"""Read per-image COCO records or LabelMe sidecars into the same GT representation."""

from __future__ import annotations

import json
from pathlib import Path, PureWindowsPath

import numpy as np

if __package__:
    from . import skeleton_metrics as sm
else:
    import skeleton_metrics as sm

TARGET = "tomato_peduncle"
GT_DIR = "Mannal_annotated_skeleton-GT"  # Spelling in the public release.


def _size(record, image):
    if PureWindowsPath(record["file_name"]).name != image:
        raise ValueError("GT filename differs from frame key")
    wh = np.array([record["width"], record["height"]], dtype=float)
    if not np.isfinite(wh).all() or np.any(wh <= 0) or np.any(wh != np.floor(wh)):
        raise ValueError("invalid GT image dimensions")
    return wh.astype(int)


def _polygon_box(points):
    p = np.asarray(points, float)
    if p.ndim != 2 or p.shape[1] != 2 or len(p) < 3:
        raise ValueError("invalid GT polygon")
    return np.r_[p.min(0), p.max(0)]


def _add_box(boxes, gid, box):
    if gid is None or gid in boxes:
        raise ValueError(f"missing or duplicate GT box group_id {gid}")
    if not np.isfinite(box).all() or np.any(box[2:] <= box[:2]):
        raise ValueError(f"invalid GT box for group {gid}")
    boxes[gid] = box


def _embedded(image, dataset):
    # The embedded object is scoped to one image, unlike a dataset-wide COCO file.
    if len(dataset["images"]) != 1:
        raise ValueError("expected exactly one multi-task_GT image per frame")
    record = dataset["images"][0]
    wh = _size(record, image)
    categories = [c["id"] for c in dataset["categories"] if c["name"] == TARGET]
    if len(categories) != 1:
        raise ValueError(f"expected one GT category named {TARGET}")
    boxes = {}
    for ann in dataset["annotations"]:
        if ann["image_id"] != record["id"]:
            raise ValueError("annotation image_id differs from the embedded image")
        if ann["category_id"] != categories[0]:
            continue
        if "bbox" in ann:
            x, y, w, h = np.asarray(ann["bbox"], float)
            box = np.array([x, y, x + w, y + h])
        else:
            polygons = ann["segmentation"]
            if not isinstance(polygons, list) or not polygons:
                raise ValueError("expected a COCO bbox or polygon segmentation")
            box = _polygon_box(np.concatenate([np.asarray(p, float).reshape(-1, 2) for p in polygons]))
        if np.any(box[:2] < 0) or np.any(box[2:] > wh + 1e-6):
            raise ValueError(f"GT box outside image for group {ann['group_id']}")
        _add_box(boxes, ann["group_id"], box)
    return wh, boxes, {}


def _sidecar(image, gt_dir):
    path = Path(gt_dir) / (Path(image).stem + ".json")
    ann = json.loads(path.read_text(encoding="utf-8-sig"))
    wh = _size(
        {"file_name": ann["imagePath"], "width": ann["imageWidth"], "height": ann["imageHeight"]}, image
    )
    boxes, manual = {}, {}
    for shape in ann["shapes"]:
        gid = shape.get("group_id")
        if shape["shape_type"] == "polygon" and shape["label"] == TARGET:
            _add_box(boxes, gid, _polygon_box(shape["points"]))
        elif shape["shape_type"] in ("line", "linestrip"):
            manual.setdefault(gid, []).append(shape)
    if set(manual) - set(boxes):
        raise ValueError("manual skeleton without a matching GT polygon")
    return wh, boxes, manual


def references(image, frame, gt_dir=None):
    """Join complete manual paths to boxes by group_id within this image."""
    if gt_dir is None:
        wh, boxes, manual = _embedded(image, frame["multi-task_GT"])
    else:
        wh, boxes, manual = _sidecar(image, gt_dir)
    if gt_dir is None or "skeleton_gt" in frame:
        items = frame["skeleton_gt"]["skeletons"]
        paths = {s["group_id"]: s["paths"] for s in items}
        if len(paths) != len(items) or set(paths) != set(boxes):
            raise ValueError("skeleton_gt groups must be unique and match the GT box groups")
    else:
        paths = {gid: manual.get(gid, []) for gid in boxes}
    refs = []
    for gid, raw in paths.items():
        branches = sm.semantic_paths(raw)
        if gt_dir is None and any(np.any(p < 0) or np.any(p >= wh) for p in branches.values()):
            raise ValueError(f"GT coordinates outside image for group {gid}")
        if gid in manual and "skeleton_gt" in frame:
            annotated = sm.semantic_paths(manual[gid])
            if any(not np.array_equal(annotated[k], branches[k]) for k in branches):
                raise ValueError(f"GT coordinates disagree for group {gid}")
        refs.append((gid, boxes[gid], {k: sm.sample_branch(p) for k, p in branches.items()}))
    return wh, refs
