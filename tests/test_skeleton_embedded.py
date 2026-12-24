"""Embedded COCO and skeleton records, including the whole-skeleton poster cases."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from makanet.tools import evaluate_skeleton as ev
from makanet.tools import skeleton_metrics as sm
from makanet.tools import skeleton_paths as sp

DEMO = Path(__file__).resolve().parents[1] / "test_demo" / "test_demo.json"


@pytest.fixture
def frames():
    # Different class IDs in COCO and the detector. The matched box starts at x=10.
    raw = [[16, 3], [16, 27], [16, 16], [20, 16], [26, 16]]
    paths = [
        {"label": label, "points": [raw[u], raw[v]]}
        for label, (u, v) in zip(sm.BRANCHES.values(), sp.TOPOLOGY)
    ]
    det = {"class": 0, "box": {"x1": 10 / 40, "y1": 0, "x2": 30 / 40, "y2": 1}, "confidence": 0.5}
    frame = {
        "multi-task_GT": {
            "images": [{"id": 11, "file_name": "a.jpg", "width": 40, "height": 32}],
            "annotations": [{"image_id": 11, "category_id": 3, "bbox": [10, 0, 20, 32], "group_id": 7}],
            "categories": [{"id": 3, "name": ev.TARGET}],
        },
        "skeleton_gt": {"skeletons": [{"group_id": 7, "paths": paths}]},
    }
    for method in ev.METHODS:
        saved = paths if method != "mask-only" else [{"label": "ridge", "points": [[16, 3.1], [16, 27]]}]
        frame[method] = {
            "detections": [dict(det, confidence=0.2), det.copy()],
            "skeletons": [{"detection_index": 1, "paths": saved}, {"detection_index": 0, "paths": []}],
        }
    return {"a.jpg": frame, "unannotated.jpg": {"skeleton_gt": None}}


def test_embedded_indexing_and_box_conversions(frames):
    frame = frames["a.jpg"]
    ann = frame["multi-task_GT"]["annotations"]
    ann.append({"image_id": 11, "category_id": 8, "group_id": 7})
    summary, rows = ev.evaluate(frames)
    assert (summary["gt_source"], summary["protocol"]) == ("embedded", "available")
    assert summary["skipped_images"] == 1 and len(summary["per_image"]) == 3
    assert all((r["group_id"], r["detection_index"], r["iou"]) == (7, 1, 1) for r in rows)
    assert all(r["D_gt"] == pytest.approx(np.hypot(20, 32)) and r["common"] for r in rows)
    del ann[0]["bbox"]
    ann[0]["segmentation"] = [[10, 0, 11, 0, 11, 2], [22, 25, 30, 25, 30, 32]]
    assert ev.evaluate(frames)[1] == rows


@pytest.mark.parametrize("error", ["duplicate", "missing", "image", "category", "detection"])
def test_bad_identities_raise_with_filename(frames, error):
    frame = frames["a.jpg"]
    coco = frame["multi-task_GT"]
    if error == "duplicate":
        coco["annotations"] *= 2
    elif error == "missing":
        frame["skeleton_gt"]["skeletons"][0]["group_id"] = 99
    elif error == "image":
        coco["annotations"][0]["image_id"] = 12
    elif error == "category":
        coco["categories"][0]["name"] = "fruit"
    else:
        frame["kpt-only"]["skeletons"][0]["detection_index"] = 0
    with pytest.raises(ValueError, match="a.jpg"):
        ev.evaluate(frames)


def test_missing_edges_and_no_paths_have_different_denominators(frames):
    frame = frames["a.jpg"]
    skel = frame["kpt-only"]["skeletons"][0]
    skel["paths"] = skel["paths"][-1:]
    frame["mask-kpt"]["skeletons"][0]["paths"] = []
    frame["mask-only"]["detections"][1]["confidence"] = 0.49
    summary, rows = ev.evaluate(frames)
    mask, kpt, joint = rows
    assert kpt["branches"] == 1 and kpt["missing_branches"] == "jp_st,jp_sb,jp_pt"
    assert kpt["pt_pb_MHD"] == 0 and kpt["MHD"] > 0 and "jp_st_MHD" not in kpt
    assert joint["status"] == "unscorable" and mask["status"] == "missed"
    assert (mask["reason"], mask["rejected_index"], mask["rejected_confidence"]) == ("below_confidence", 0, 0.2)
    assert "MHD" not in mask and "MHD" not in joint
    assert summary["detection"]["mask-kpt"]["coverage"] == 1
    assert summary["detection"]["mask-only"]["coverage"] == 0
    assert not any(r["common"] for r in rows)
    assert ev.evaluate(frames, protocol="strict")[1][1]["status"] == "unscorable"


def test_missing_saved_path_is_distinct_from_detections_only(frames):
    flow = frames["a.jpg"]["kpt-only"]
    flow["detections"][1]["keypoints"] = {
        "x": [0.4, 0.4, 0.4, 0.5, 0.65],
        "y": [3 / 32, 27 / 32, 0.5, 0.5, 0.5],
    }
    flow["skeletons"].pop(0)
    row = ev.evaluate(frames)[1][1]
    assert (row["status"], row["path_source"]) == ("unscorable", "missing")
    del flow["skeletons"]
    rebuilt = ev.evaluate(frames)[1][1]
    assert (rebuilt["status"], rebuilt["path_source"], rebuilt["MHD"]) == ("scored", "rebuilt", 0)


def test_fixed_endpoint_control_requires_stored_geometry(frames):
    flow = frames["a.jpg"]["mask-kpt"]
    del flow["skeletons"]
    summary, rows = ev.evaluate(frames, mode="fixed-endpoints")
    assert all(r["status"] == "unscorable" and r["path_source"] == "missing" for r in rows)
    assert all(s["matched_unscored"] == 1 and s["FN"] == 0 for s in summary["detection"].values())


def test_unmatched_predictions_and_conflicting_boxes(frames):
    frame = frames["a.jpg"]
    frame["multi-task_GT"]["annotations"].append(
        {"image_id": 11, "category_id": 3, "bbox": [11, 0, 20, 32], "group_id": 5}
    )
    skels = frame["skeleton_gt"]["skeletons"]
    skels.insert(0, dict(skels[0], group_id=5))
    frame["mask-only"]["detections"].append(
        dict(frame["mask-only"]["detections"][1], box={"x1": 0, "y1": 0, "x2": 0.1, "y2": 1})
    )
    frame["kpt-only"] = {"detections": []}
    summary, rows = ev.evaluate(frames)
    assert summary["detection"]["mask-only"]["FP"] == 1
    assert summary["detection"]["kpt-only"]["miss_reasons"] == {"no_eligible_box": 2}
    assert rows[0]["group_id"] == 5 and rows[0]["reason"] == "assignment_conflict"
    assert rows[3]["group_id"] == 7 and rows[3]["iou"] == 1


def test_three_available_branches_keep_4000_points():
    lines = {k: [[i, 0], [i, 1]] for i, k in enumerate(list(sm.BRANCHES)[1:])}
    whole, branches = sm.sample_semantic(lines)
    assert [len(b) for b in branches.values()] == [1000] * 3
    assert np.bincount(whole[:, 0].astype(int)).tolist() == [1334, 1333, 1333]


def test_missing_junction_cannot_become_a_crop_corner():
    det = {
        "keypoints": {"x": [0.4, 0.4, 0, 0.5, 0.6], "y": [0.2, 0.8, 0, 0.5, 0.5], "visible": [1, 1, 0, 1, 1]}
    }
    paths = sp.build_paths("kpt-only", det, np.array([100, 100]), np.array([10, 10, 90, 90]))
    assert [p["label"] for p in paths] == ["peduncle_top-peduncle_bottom"]
    np.testing.assert_array_equal(paths[0]["points"], [[50, 50], [60, 50]])


@pytest.mark.skipif(not DEMO.is_file(), reason="optional demo is absent")
def test_whole_skeleton_demo(tmp_path):
    assert (DEMO.parent / "test_image.jpg").is_file()
    ev.main([str(DEMO), "--out", str(tmp_path), "--trace", "test_image.jpg", "2", "all"])
    s = json.loads((tmp_path / "summary.json").read_text())
    with (tmp_path / "instances.csv").open() as f:
        rows = {(r["image"], r["group_id"], r["method"]): r for r in csv.DictReader(f)}
    assert s["images"] == 1 and len(rows) == 4 * 3 and len(s["per_image"]) == 3
    expected = {
        "mask-only": (4, 0.022593969, 0.043185717),
        "kpt-only": (4, 0.027771073, 0.098198337),
        "mask-kpt": (4, 0.017747745, 0.040775940),
    }
    assert len(s["metrics"]) == 6
    for m in s["metrics"]:
        assert (m["n"], m["MHD"], m["HD95"]) == pytest.approx(expected[m["method"]])
    ridge = rows["test_image.jpg", "3", "mask-only"]
    assert ridge["components"] == "2" and float(ridge["HD95"]) == pytest.approx(0.04074901)
    for method, scores in {
        "kpt-only": (0.06574567, 0.26570179),
        "mask-only": (0.02183646, 0.04175746),
        "mask-kpt": (0.01261640, 0.03063880),
    }.items():
        row = rows["test_image.jpg", "2", method]
        assert (float(row["MHD"]), float(row["HD95"])) == pytest.approx(scores)
        with (tmp_path / f"neighbors_test_image_2_{method}.csv").open() as f:
            d = np.array([float(line["distance_px"]) for line in csv.DictReader(f)])
        assert len(d) == 8000
        assert np.percentile(d, 95) / float(row["D_gt"]) == pytest.approx(scores[1])
        assert 0.5 * (
            d[:4000].mean() / float(row["D_gt"]) + d[4000:].mean() / float(row["D_pred"])
        ) == pytest.approx(scores[0])
    assert rows["test_image.jpg", "2", "kpt-only"]["branches"] == "1"
    frames = json.loads(DEMO.read_text())
    strict, _ = ev.evaluate(frames, protocol="strict")
    assert [strict["detection"][m]["scored"] for m in ev.METHODS] == [4, 3, 3]
    assert all(strict["detection"][m]["matched"] == expected[m][0] for m in ev.METHODS)
    fixed, _ = ev.evaluate(frames, mode="fixed-endpoints")
    chord = next(r for r in fixed["metrics"] if r["method"] == "chord" and r["subset"] == "common")
    assert (chord["n"], chord["MHD"], chord["HD95"]) == pytest.approx((4, 0.01954473, 0.04516578))
