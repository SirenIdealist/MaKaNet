"""Small deterministic CPU tests. No external weights or release data required."""

import csv
import json

import numpy as np
import pytest

from makanet.tools import evaluate_skeleton as ev
from makanet.tools import skeleton_metrics as sm
from makanet.tools import skeleton_paths as sp


def test_arc_sampling_preserves_endpoints_and_never_bridges_gaps():
    ref = sm.sample_branch([[0, 0], [0, 1], [3, 1]], 5)
    np.testing.assert_allclose(ref, [[0, 0], [0, 1], [1, 1], [2, 1], [3, 1]])
    ridge = sm.sample_ridges([[[0, 0], [1, 0]], [[10, 0], [13, 0]]], 4)
    np.testing.assert_allclose(ridge, [[0.5, 0], [10.5, 0], [11.5, 0], [12.5, 0]])
    with pytest.raises(sm.Unscorable):
        sm.sample_ridges([[[2, 2], [2, 2]]])


def test_independent_nearest_neighbors_and_normalization():
    gt, pred = [[0, 0], [1, 0]], [[0, 0], [5, 0]]
    d = sm.nearest_neighbors(gt, pred)
    np.testing.assert_array_equal(d.pred_index, [0, 0])
    np.testing.assert_array_equal(d.gt_index, [0, 1])
    # Forward distances 0,1. Reverse distances 0,4. Pooled P95 is 3.55.
    result = sm.score_points(gt, pred, d_gt=10, d_pred=20)
    assert result["MHD"] == pytest.approx(0.075)
    assert result["HD95"] == pytest.approx(0.355)
    with pytest.raises(ValueError):
        sm.score_points(gt, pred, 0, 1)


def test_maximum_cardinality_and_iou_cutoff():
    # Taking the perfect first pair greedily would leave GT 1 without a match.
    p = [[0, 0, 10, 10], [0, 0, 5, 10]]
    g = [[0, 0, 10, 10], [2, 0, 12, 10]]
    pairs = ev.match_boxes(p, g)
    assert pairs[0] == (1, 0.5)
    assert pairs[1] == pytest.approx((0, 2 / 3))
    assert ev.match_boxes(p, g, 0.7) == {0: (0, 1)}
    assert ev.match_boxes([], g) == {}


def test_trace_keeps_loops_and_separate_components():
    ridge = np.zeros((10, 10), bool)
    ridge[[0, 1, 1, 2, 6, 7], [1, 0, 2, 1, 6, 7]] = True
    paths = sp.trace_ridges(ridge)
    assert sp.ridge_components(paths, [10, 10]) == 2
    edges = [frozenset((a, b)) for p in paths for a, b in zip(p["points"], p["points"][1:])]
    assert len(edges) == len(set(edges)) == 5
    assert any(p["points"][0] == p["points"][-1] for p in paths)


@pytest.fixture
def example(tmp_path):
    points = [[16, 5], [16, 27], [16, 16], [20, 16], [26, 16]]
    edges = [
        {"label": lab, "points": [points[i], points[j]]}
        for lab, (i, j) in zip(sm.BRANCHES.values(), sp.TOPOLOGY)
    ]
    reverse = {"label": "stem_top-join_point", "points": edges[0]["points"][::-1]}
    manual = [reverse, *edges[1:]]
    polygon = {
        "shape_type": "polygon",
        "label": ev.TARGET,
        "group_id": 7,
        "points": [[0, 0], [32, 0], [32, 32], [0, 32]],
    }
    ann = {
        "imagePath": "test.jpg",
        "imageWidth": 32,
        "imageHeight": 32,
        "shapes": [polygon] + [dict(p, shape_type="linestrip", group_id=7) for p in manual],
    }
    (tmp_path / "test.json").write_text(json.dumps(ann))
    det = {
        "class": 0,
        "confidence": 0.5,
        "box": {"x1": 0, "y1": 0, "x2": 1, "y2": 1},
        "keypoints": {"x": [x / 32 for x, y in points], "y": [y / 32 for x, y in points]},
        "segments": {"x": [0.3, 0.75, 0.75, 0.3], "y": [0.1, 0.1, 0.9, 0.9]},
    }
    paths = [[(16, 5), (16, 6)], [(16, 10), (16, 11)]]
    frame = {"skeleton_gt": {"skeletons": [{"group_id": 7, "paths": manual}]}}
    for method in ev.METHODS:
        if method == "mask-only":
            raw = [{"label": "ridge", "points": p} for p in paths]
        elif method == "kpt-only":
            raw = edges
        else:
            raw = [
                {
                    "label": e["label"],
                    "points": np.linspace(a, b, int(np.linalg.norm(np.subtract(a, b))) + 1).tolist(),
                }
                for e in edges
                for a, b in [e["points"]]
            ]
        frame[method] = {
            "detections": [det.copy()],
            "skeletons": [{"detection_index": 0, "status": "ok", "paths": raw}],
        }
    return {"test.jpg": frame, "skip.jpg": {"skeleton_gt": None}}


def test_matched_invalid_is_distinct_from_missed(example, tmp_path):
    frame = example["test.jpg"]
    frame["mask-kpt"]["skeletons"][0]["paths"].pop()
    frame["kpt-only"]["detections"][0]["confidence"] = 0.499
    summary, rows = ev.evaluate(example, tmp_path)
    stats = summary["detection"]
    assert summary["skipped_images"] == 1
    assert stats["mask-only"]["disconnected_scored"] == 1
    assert stats["mask-kpt"]["matched_unscored"] == 1
    assert stats["mask-kpt"]["FN"] == 0
    assert stats["kpt-only"]["FN"] == 1
    assert all("MHD" not in r for r in rows if r["status"] != "scored")
    assert all(m["n"] == 0 and m["HD95"] is None for m in summary["metrics"] if m["subset"] == "common")


def test_default_status_and_cli_trace(example, tmp_path):
    del example["test.jpg"]["mask-only"]["detections"][0]["confidence"]
    with pytest.raises(ValueError, match="missing confidence"):
        ev.evaluate(example, tmp_path, conf=0.6)
    file = tmp_path / "model_inference.json"
    file.write_text(json.dumps(example))
    out = tmp_path / "out"
    ev.main(
        [str(file), "--gt-dir", str(tmp_path), "--out", str(out), "--trace", "test.jpg", "7", "mask-only"]
    )
    with (out / "instances.csv").open() as f:
        rows = {r["method"]: r for r in csv.DictReader(f)}
    assert rows["mask-only"]["components"] == "2"
    assert rows["mask-only"]["jp_st_MHD"] == ""
    assert float(rows["kpt-only"]["MHD"]) == pytest.approx(0)
    assert float(rows["mask-kpt"]["jp_st_HD95"]) == pytest.approx(0)
    with next(out.glob("neighbors_*.csv")).open() as f:
        assert len(list(csv.DictReader(f))) == 8000


def test_fixed_mode_reconstructs_from_single_raw_result(example, tmp_path):
    pytest.importorskip("skimage.morphology")
    joint = example["test.jpg"]["mask-kpt"]["detections"]
    frames = {"test.jpg": {"mask-kpt": {"detections": joint}}}
    summary, rows = ev.evaluate(frames, tmp_path, mode="fixed")
    assert all(r["status"] == "scored" and r["path_source"] == "rebuilt" for r in rows)
    assert all(r["source"] == "mask-kpt" and r["common"] for r in rows)
    assert all(d["matched"] == d["scored"] == 1 for d in summary["detection"].values())


def test_other_classes_cannot_match(example, tmp_path):
    for method in ev.METHODS:
        example["test.jpg"][method]["detections"][0]["class"] = 1
    summary, _ = ev.evaluate(example, tmp_path)
    assert all(d["FNR"] == 1 and d["retained"] == 0 for d in summary["detection"].values())
