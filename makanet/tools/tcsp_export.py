"""Export TCSP coordinates from per-image inference JSON files."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline


def _edge(edge, path, origin, samples):
    points = np.asarray(path, dtype=float)
    if samples > 0 and len(points) > 1:
        spline = CubicSpline(np.linspace(0, 1, len(points)), points, bc_type="natural")
        points = spline(np.linspace(0, 1, samples))

    def coordinates(xy):
        return [[round(float(x), 2), round(float(y), 2)] for x, y in xy]

    return {
        "edge": edge,
        "num_points": len(points),
        "points_local": coordinates(points),
        "points_global": coordinates(points + origin),
    }


def _export(source, args, plan, topology):
    data = json.loads(source.read_text(encoding="utf-8-sig"))
    height, width = data["orig_shape"]
    detections = [
        d
        for d in data["detections"]
        if d.get("confidence", 0) >= args.conf_thr and len((d.get("keypoints") or {}).get("x", [])) >= 5
    ]
    entities = []
    for det in sorted(detections, key=lambda d: d.get("confidence", 0), reverse=True):
        result = plan(
            det,
            height,
            width,
            blur_sigma=args.blur_sigma,
            soft_threshold=args.soft_threshold,
            alpha=args.alpha,
            beta=args.beta,
            gamma=args.gamma,
        )
        origin = result["bbox"][:2]
        points = result["kps"].round(2)
        entities.append(
            {
                "index": len(entities),
                "confidence": round(float(det.get("confidence", 0)), 4),
                "name": det.get("name", "obj"),
                "bbox_global": result["bbox"],
                "keypoints_local": points.tolist(),
                "keypoints_global": (points + origin).round(2).tolist(),
                "paths": [
                    _edge(edge, path, origin, args.path_smooth)
                    for edge, path in zip(topology, result["skeleton_paths"])
                ],
            }
        )
    if entities:
        target = args.output / source.stem / "skeleton_points.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "image": data.get("image", source.stem + ".jpg"),
            "orig_shape": [height, width],
            "entities": entities,
        }
        target.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        print(target)


def main(plan, topology):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-j",
        "--json-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "model_inference",
        help="File or directory of JSON records with orig_shape and normalized detections",
    )
    parser.add_argument("-o", "--output", type=Path, default=Path("runs/skeleton/tcsp"))
    parser.add_argument("--conf-thr", type=float, default=0.25)
    parser.add_argument("--blur-sigma", type=float, default=2.0)
    parser.add_argument("--soft-threshold", type=float, default=0.5)
    parser.add_argument("--alpha", type=float, default=0.2)
    parser.add_argument("--beta", type=float, default=5.0)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument(
        "--path-smooth", type=int, default=0, help="Spline samples per path (0 keeps pixel paths)"
    )
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    src = args.json_dir
    files = [src] if src.is_file() else sorted(p for p in src.glob("*.json") if not p.name.startswith("._"))
    if not files:
        parser.error(f"No JSON files found at {src}")
    for source in files[: args.limit]:
        try:
            _export(source, args, plan, topology)
        except (KeyError, TypeError, ValueError, OSError) as exc:
            parser.error(f"{source}: {exc}")
