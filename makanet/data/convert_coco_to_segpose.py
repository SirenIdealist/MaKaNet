"""Convert a COCO keypoint+segmentation annotation JSON to the ``segment_pose`` label format.

Each label line is::

    cls cx cy w h (kpt_x kpt_y kpt_vis) * nkpt  [seg_x1 seg_y1 ...]
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def rle2polygon(rle):
    """Decode a COCO RLE mask to a polygon (list of [x, y, ...] contour points)."""
    import cv2
    from pycocotools import mask

    m = mask.decode(rle)
    m[m > 0] = 255
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons = []
    for contour in contours:
        epsilon = 0.001 * cv2.arcLength(contour, True)
        contour_approx = cv2.approxPolyDP(contour, epsilon, True)
        polygons.append(contour_approx.flatten().tolist())
    return polygons


def merge_multi_segment(segments):
    """Merge multiple polygon segments into one flat coordinate list (greedy nearest-neighbour)."""
    segments = [np.array(s).reshape(-1, 2) for s in segments]
    merged = segments[0]
    for s in segments[1:]:
        d = ((merged[-1] - s[:, None].T) ** 2).sum(-1).argmin()
        merged = np.concatenate([merged, s[d:]])
    return merged


def convert(json_path, image_dir, label_dir, nkpt=4, cat_ids=None, cls91to80=False):
    """Write one ``<stem>.txt`` per image in ``segment_pose`` format."""
    with open(json_path) as f:
        data = json.load(f)

    images = {img['id']: img for img in data['images']}
    img_to_anns = defaultdict(list)
    for ann in data['annotations']:
        if ann.get('iscrowd'):
            continue
        img_to_anns[ann['image_id']].append(ann)

    label_dir = Path(label_dir)
    label_dir.mkdir(parents=True, exist_ok=True)

    for img_id, anns in img_to_anns.items():
        img = images[img_id]
        w, h = img['width'], img['height']
        stem = Path(img['file_name']).stem
        lines = []
        for ann in anns:
            if cat_ids is not None and ann['category_id'] not in cat_ids:
                continue
            cls = ann['category_id'] - 1
            box = np.array(ann['bbox'], dtype=np.float64)
            box[:2] += box[2:] / 2  # xy top-left -> center
            box[[0, 2]] /= w
            box[[1, 3]] /= h

            kps = np.array(ann.get('keypoints', [0.0] * (nkpt * 3)), dtype=np.float64).reshape(-1, 3)
            if len(kps) < nkpt:
                kps = np.vstack([kps, np.zeros((nkpt - len(kps), 3))])
            kps[:, 0] /= w
            kps[:, 1] /= h

            seg = []
            if ann.get('segmentation'):
                if isinstance(ann['segmentation'], dict):
                    ann['segmentation'] = rle2polygon(ann['segmentation'])
                if len(ann['segmentation']) > 1:
                    seg = (merge_multi_segment(ann['segmentation']) / np.array([w, h])).reshape(-1).tolist()
                elif ann['segmentation']:
                    seg = (np.array(ann['segmentation'][0]).reshape(-1, 2) / np.array([w, h])).reshape(-1).tolist()

            toks = [f'{int(cls)}', *[f'{v:g}' for v in box]]
            for x, y, v in kps:
                toks += [f'{x:g}', f'{y:g}', f'{int(v)}']
            toks += [f'{v:g}' for v in seg]
            lines.append(' '.join(toks))

        (label_dir / f'{stem}.txt').write_text('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser(description='Convert COCO keypoint+seg JSON to segment_pose labels.')
    parser.add_argument('--json', required=True)
    parser.add_argument('--image-dir', required=True)
    parser.add_argument('--labels', required=True)
    parser.add_argument('--nkpt', type=int, default=4)
    parser.add_argument('--cat-ids', type=int, nargs='*', default=None)
    args = parser.parse_args()
    convert(args.json, args.image_dir, args.labels, nkpt=args.nkpt, cat_ids=args.cat_ids)


if __name__ == '__main__':
    main()
