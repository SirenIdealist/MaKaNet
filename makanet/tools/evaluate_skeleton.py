"""Evaluate MaKaNet whole skeletons and semantic branches on matched instances."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

if __package__:
    from . import skeleton_metrics as sm
    from . import skeleton_paths as sp
    from .skeleton_data import GT_DIR, TARGET, references
    from .skeleton_matching import match_boxes, match_frame
    from .skeleton_report import image_summary, summarize, write_results, write_trace
else:
    import skeleton_metrics as sm
    import skeleton_paths as sp
    from skeleton_data import GT_DIR, TARGET, references
    from skeleton_matching import match_boxes, match_frame
    from skeleton_report import image_summary, summarize, write_results, write_trace

__all__ = ["evaluate", "main", "match_boxes", "write_results"]
METHODS = ("mask-only", "kpt-only", "mask-kpt")
MODES = ("independent", "fixed", "fixed-endpoints")


def _samples(method, paths, det, wh, box, row, protocol):
    strict = protocol == "strict"
    if method == "mask-only":
        row["components"] = sp.ridge_components(paths, wh, strict=strict)
        return sm.sample_ridges([p["points"] for p in paths]), {}
    lines = sm.semantic_paths(paths, allow_partial=not strict)
    row["branches"] = len(lines)
    row["missing_branches"] = ",".join(k for k in sm.BRANCHES if k not in lines)
    if strict:
        kp = sp.keypoints(det, wh, box) if "keypoints" in det else None
        for line, (u, v) in zip(lines.values(), sp.TOPOLOGY):
            if kp is not None and not np.array_equal(line[[0, -1]], kp[[u, v]]):
                raise sm.Unscorable("path endpoints disagree with the predicted landmarks")
            if method == "mask-kpt" and not np.all(np.abs(np.diff(line, axis=0)).sum(1) == 1):
                raise sm.Unscorable("expected a 4-neighbor TCSP pixel path")
            if method in ("chord", "kpt-only") and len(line) != 2:
                raise sm.Unscorable("expected straight segments with two endpoints")
    elif any(np.any(p < 0) or np.any(p >= wh) for p in lines.values()):
        raise sm.Unscorable("semantic path coordinates outside image")
    return sm.sample_semantic(lines)


def _diagonal(box):
    return float(np.linalg.norm(box[2:] - box[:2]))


def _evaluate_pair(row, candidate, refs, wh, mode, trace, protocol):
    i, det, box, skel = candidate
    method = row["method"]
    has_record = skel is not None and skel.get("status") != "below_threshold"
    use_cache = has_record and (method == row["source"] or method == "chord")
    row.update(
        detection_index=i,
        confidence=det.get("confidence"),
        D_pred=_diagonal(box),
        path_source="stored" if use_cache else "rebuilt",
    )
    try:
        if mode == "fixed-endpoints" and not has_record:
            row["path_source"] = "missing"
            raise sm.Unscorable("fixed-endpoints requires stored TCSP paths")
        if use_cache and skel.get("paths") is None:
            row["path_source"] = "missing"
            raise sm.Unscorable("missing stored paths")
        paths = skel["paths"] if use_cache else sp.build_paths(method, det, wh, box)
        if method == "chord":
            row["path_source"] = "stored_endpoints"
            paths = sp.chords(paths)
        pred, branches = _samples(method, paths, det, wh, box, row, protocol)
    except sm.Unscorable as exc:
        row.update(status="unscorable", reason=str(exc))
        return
    gt = np.concatenate(list(refs.values()))
    nn = sm.nearest_neighbors(gt, pred)
    row.update(status="scored", **sm.normalized_scores(nn, row["D_gt"], row["D_pred"]))
    for key, p in branches.items():
        scores = sm.score_points(refs[key], p, row["D_gt"], row["D_pred"])
        for metric in ("MHD", "HD95"):
            row[f"{key}_{metric}"] = scores[metric]
    if trace is not None:
        trace(row, gt, pred, nn)


def evaluate(frames, gt_dir=None, *, mode="independent", conf=0.5, iou=0.5, trace=None, protocol="auto"):
    """Evaluate a mapping keyed by image basename. Return JSON-ready summary and GT rows.

    Omit gt_dir for embedded COCO GT. With protocol="auto", embedded GT uses
    available paths and external sidecars use the original strict checks.
    In fixed mode all methods share the mask-kpt assignment. An optional
    trace(row, gt_points, pred_points, distances) receives each scored pair.
    """
    if not isinstance(frames, dict):
        raise ValueError("expected a mapping keyed by image basename")
    if mode not in MODES or not (0 <= conf <= 1 and 0 <= iou <= 1):
        raise ValueError("invalid mode or threshold")
    if protocol == "auto":
        protocol = "available" if gt_dir is None else "strict"
    if protocol not in ("strict", "available"):
        raise ValueError("unknown sampling protocol")
    methods = ("chord", "mask-kpt") if mode == "fixed-endpoints" else METHODS
    sources = {m: m if mode == "independent" else "mask-kpt" for m in methods}
    counts = {source: Counter() for source in sources.values()}
    image_stats = []
    rows, annotated = [], 0
    for image in sorted(frames):
        frame = frames[image]
        if not isinstance(frame, dict):
            raise ValueError(f"{image}: expected an image object")
        if "skeleton_gt" in frame and frame["skeleton_gt"] is None:
            continue
        if Path(image).name != image:
            raise ValueError(f"expected an image basename, got {image!r}")
        try:
            wh, refs = references(image, frame, gt_dir)
            annotated += 1
            gt_boxes = [box for _, box, _ in refs]
            assignments = {
                source: match_frame(frame[source], wh, gt_boxes, conf, iou, count)
                for source, count in counts.items()
            }
            first = len(rows)
            for j, (gid, gt_box, samples) in enumerate(refs):
                instance = []
                for method, source in sources.items():
                    candidates, pairs, missed = assignments[source]
                    row = {
                        "image": image,
                        "group_id": gid,
                        "method": method,
                        "source": source,
                        "status": "missed",
                        "D_gt": _diagonal(gt_box),
                    }
                    if j in pairs:
                        idx, row["iou"] = pairs[j]
                        _evaluate_pair(row, candidates[idx], samples, wh, mode, trace, protocol)
                    else:
                        row.update(missed[j])
                    instance.append(row)
                common = all(r["status"] == "scored" for r in instance)
                for r in instance:
                    r["common"] = common
                rows.extend(instance)
            for method, source in sources.items():
                candidates, pairs, _ = assignments[source]
                image_stats.append(image_summary(image, method, rows[first:], candidates, pairs))
        except (KeyError, ValueError, IndexError, TypeError, AttributeError) as exc:
            raise ValueError(f"{image}: {exc}") from exc
    if not rows:
        raise ValueError("no annotated tomato_peduncle instances found")
    stats, metrics = summarize(rows, {m: counts[source] for m, source in sources.items()})
    summary = {
        "mode": mode,
        "gt_source": "embedded" if gt_dir is None else "sidecar",
        "protocol": protocol,
        "per_image": image_stats,
        "target_class": TARGET,
        "confidence": conf,
        "box_iou": iou,
        "samples_per_branch": sm.PER_BRANCH,
        "partial_sampling": "equal_split" if protocol == "available" else "unscorable",
        "samples_per_skeleton": sm.TOTAL,
        "images": len(frames),
        "annotated_images": annotated,
        "skipped_images": len(frames) - annotated,
        "detection": stats,
        "metrics": metrics,
    }
    return summary, rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="per-image JSON or release directory")
    parser.add_argument(
        "--protocol",
        choices=("auto", "available", "strict"),
        default="auto",
        help="default: available paths for embedded GT, strict checks for sidecars",
    )
    parser.add_argument(
        "--gt-dir", type=Path, help=f"override embedded GT boxes with sidecars (legacy default: {GT_DIR})"
    )
    parser.add_argument("--out", type=Path, help="output directory (default: runs/skeleton/<mode>)")
    parser.add_argument(
        "--mode",
        choices=MODES,
        default="independent",
        help="independent workflows, fixed MaKaNet detections, or stored TCSP paths vs their chords",
    )
    parser.add_argument("--conf", type=float, default=0.5, help="minimum detection confidence")
    parser.add_argument("--iou", type=float, default=0.5, help="minimum box IoU for GT assignment")
    parser.add_argument(
        "--trace",
        nargs=3,
        metavar=("IMAGE", "GROUP_ID", "METHOD"),
        help="export both directions for one scored instance (METHOD may be all)",
    )
    args = parser.parse_args(argv)
    path = args.input
    if path.is_dir():
        path = path / (
            "test_demo.json"
            if (path / "test_demo.json").is_file() and not (path / "model_inference.json").exists()
            else "model_inference.json"
        )
    out = args.out or Path("runs") / "skeleton" / args.mode
    selected = []

    def collect(row, gt, pred, nn):
        if [row["image"], str(row["group_id"])] == args.trace[:2] and args.trace[2] in ("all", row["method"]):
            selected.append((row["method"], gt, pred, nn))

    try:
        frames = json.loads(path.read_text(encoding="utf-8-sig"))
        gt_dir = args.gt_dir
        if (
            gt_dir is None
            and isinstance(frames, dict)
            and not any(isinstance(f, dict) and "multi-task_GT" in f for f in frames.values())
        ):
            gt_dir = path.parent / GT_DIR
        summary, rows = evaluate(
            frames,
            gt_dir,
            protocol=args.protocol,
            mode=args.mode,
            conf=args.conf,
            iou=args.iou,
            trace=collect if args.trace else None,
        )
        if args.trace and not args.trace[1].isdigit():
            parser.error("--trace GROUP_ID must be a nonnegative integer")
        if args.trace and not selected:
            parser.error("--trace needs a scored IMAGE GROUP_ID METHOD (or all)")
        if args.trace:
            summary["trace"] = {
                "image": args.trace[0],
                "group_id": int(args.trace[1]),
                "method": args.trace[2],
                "exported_methods": [item[0] for item in selected],
            }
        write_results(out, summary, rows)
        for method, gt, pred, nn in selected:
            write_trace(out, args.trace[0], args.trace[1], method, gt, pred, nn)
    except (ValueError, OSError, ImportError) as exc:
        parser.error(str(exc))
    print(
        f"{args.mode} ({summary['gt_source']}, {summary['protocol']}): "
        f"{summary['annotated_images']}/{summary['images']} images annotated"
    )
    if any(item["archived_status"] for item in summary["detection"].values()):
        print("Confidence absent for some detections. Using archived statuses at 0.5.")
    for method, item in summary["detection"].items():
        print(
            f"{method:10} matched={item['matched']}/{item['gt']}  FN={item['FN']}  "
            f"FP={item['FP']}  coverage={item['coverage']:.2%}  "
            f"FNR={item['FNR']:.2%}  matched_unscored={item['matched_unscored']}"
        )
    print("subset    method        n       MHD      HD95")
    for r in summary["metrics"]:
        values = " ".join(f"{r[k]:9.5f}" if r[k] is not None else "       NA" for k in ("MHD", "HD95"))
        print(f"{r['subset']:9} {r['method']:10} {r['n']:4d} {values}")
    print(f"Results: {out}")


if __name__ == "__main__":
    main()
