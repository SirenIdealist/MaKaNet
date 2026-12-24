"""Data-label parsing for multi-task (bbox + instance mask + keypoints)"""

from __future__ import annotations

import os

import numpy as np
from PIL import Image, ImageOps

from ultralytics.yolo.data.utils import IMG_FORMATS, exif_size

__all__ = ['verify_image_label_seg_pose']


def verify_image_label_seg_pose(args):
    """Verify and parse one image-label pair for multi-task (bbox + instance mask + keypoints).

    """
    im_file, lb_file, prefix, keypoint_flag, num_cls, nkpt, ndim = args
    nm = nf = ne = nc = 0
    msg = ''
    segments, keypoints = [], None
    try:
        # -------- image verification --------
        im = Image.open(im_file)
        im.verify()
        shape_wh = exif_size(im)              # (w, h) orientation-corrected
        shape = (shape_wh[1], shape_wh[0])    # -> (h, w)
        assert (shape[0] > 9) & (shape[1] > 9), f'image size {shape} <10 pixels'
        assert im.format.lower() in IMG_FORMATS, f'invalid image format {im.format}'
        if im.format.lower() in ('jpg', 'jpeg'):
            with open(im_file, 'rb') as f:
                f.seek(-2, 2)
                if f.read() != b'\xff\xd9':
                    ImageOps.exif_transpose(Image.open(im_file)).save(im_file, 'JPEG', subsampling=0, quality=100)
                    msg = f'{prefix}WARNING ⚠️ {im_file}: corrupt JPEG restored and saved'

        # -------- label parsing --------
        if os.path.isfile(lb_file):
            nf = 1
            with open(lb_file) as f:
                rows = [r.split() for r in f.read().strip().splitlines() if r.strip()]

            kp_total = nkpt * ndim
            min_tokens = 5 + kp_total
            if len(rows) == 0:
                ne = 1
                lb = np.zeros((0, 5), dtype=np.float32)
                keypoints = np.zeros((0, nkpt, ndim), dtype=np.float32)
                segments = []
                return im_file, lb, shape, segments, keypoints, nm, nf, ne, nc, msg

            lb_records = []
            segments = []
            for li, tokens in enumerate(rows):
                tlen = len(tokens)
                if tlen < min_tokens:
                    raise ValueError(f'Row {li} token count {tlen} < required {min_tokens} '
                                     f'(cls + bbox4 + {nkpt}*{ndim})')

                cls = float(tokens[0])
                bbox = list(map(float, tokens[1:5]))
                kps_flat = list(map(float, tokens[5:5 + kp_total]))
                seg_tokens = tokens[5 + kp_total:]

                if seg_tokens:
                    if len(seg_tokens) % 2 != 0:
                        raise ValueError(f'Row {li} segment token count {len(seg_tokens)} not even')
                    seg = np.array(list(map(float, seg_tokens)), dtype=np.float32).reshape(-1, 2)
                else:
                    seg = np.zeros((0, 2), dtype=np.float32)
                segments.append(seg)

                lb_records.append([cls, *bbox, *kps_flat])

            lb_full = np.array(lb_records, dtype=np.float32)  # (N, 5 + kp_total)

            # class range check
            if lb_full.shape[0]:
                if not np.isfinite(lb_full).all():
                    raise ValueError(f'Row contains NaN or infinity')
                if (lb_full[:, 0] < 0).any() or not np.equal(lb_full[:, 0], np.floor(lb_full[:, 0])).all():
                    raise ValueError('Class indices must be non-negative integers')
                max_cls = int(lb_full[:, 0].max())
                if num_cls is not None:
                    assert max_cls < num_cls, \
                        f'Label class {max_cls} exceeds dataset class count {num_cls} (0~{num_cls-1})'
            # Boxes and polygons are normalized. Negative keypoint coordinates remain
            # valid because the YOLO pose format uses them to represent missing points.
            if lb_full.shape[0]:
                if not ((lb_full[:, 1:5] >= 0).all() and (lb_full[:, 1:5] <= 1).all()):
                    raise ValueError('Bounding boxes must be normalized to [0, 1]')
                for seg in segments:
                    if seg.size and ((seg < 0).any() or (seg > 1).any()):
                        raise ValueError('Polygon coordinates must be normalized to [0, 1]')

            keypoints = lb_full[:, 5:5 + kp_total].reshape(-1, nkpt, ndim)
            lb = lb_full[:, :5]

        else:
            nm = 1
            lb = np.zeros((0, 5), dtype=np.float32)
            keypoints = np.zeros((0, nkpt, ndim), dtype=np.float32)
            segments = []

        return im_file, lb, shape, segments, keypoints, nm, nf, ne, nc, msg

    except Exception as e:
        nc = 1
        msg = f'{prefix}WARNING ⚠️ {im_file}: ignoring corrupt image/label: {e}'
        return [None, None, None, None, None, nm, nf, ne, nc, msg]
