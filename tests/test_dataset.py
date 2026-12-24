"""Tests for the segment_pose label parser and converter."""

from __future__ import annotations

import numpy as np
import pytest

from makanet.data.utils import verify_image_label_seg_pose


def _run_label(tmp_path, tokens, nkpt=4, ndim=3):
    img = tmp_path / 'img.jpg'
    lbl = tmp_path / 'img.txt'
    # 1x1 JPEG
    from PIL import Image
    Image.new('RGB', (64, 64), (255, 255, 255)).save(img)
    lbl.write_text(' '.join(tokens) + '\n')
    args = (str(img), str(lbl), 'PREFIX', True, 1, nkpt, ndim)
    return verify_image_label_seg_pose(args)


def test_parse_bbox_kpts_segments(tmp_path):
    tokens = ['0', '0.5', '0.5', '0.3', '0.4']  # cls + bbox
    tokens += ['0.45', '0.40', '2', '0.50', '0.60', '2', '0.55', '0.60', '2', '0.50', '0.35', '2']  # 4 kpts
    tokens += ['0.45', '0.40', '0.50', '0.40', '0.50', '0.45', '0.45', '0.45']  # polygon
    im_file, lb, shape, segments, keypoints, nm, nf, ne, nc, msg = _run_label(tmp_path, tokens)

    assert im_file is not None
    assert lb.shape == (1, 5)
    assert keypoints.shape == (1, 4, 3)
    assert len(segments) == 1 and segments[0].shape == (4, 2)
    assert nf == 1 and nc == 0


def test_parse_empty_segment(tmp_path):
    tokens = ['0', '0.5', '0.5', '0.3', '0.4']
    tokens += ['0.45', '0.40', '2'] * 4  # 4 kpts, no polygon
    _, lb, _, segments, keypoints, *_ = _run_label(tmp_path, tokens)
    assert lb.shape == (1, 5)
    assert keypoints.shape == (1, 4, 3)
    assert segments[0].shape == (0, 2)


def test_parse_odd_segment_tokens_is_corrupt(tmp_path):
    tokens = ['0', '0.5', '0.5', '0.3', '0.4'] + ['0.45', '0.40', '2'] * 4 + ['0.45']  # 1 extra token
    _, lb, _, segments, keypoints, nm, nf, ne, nc, msg = _run_label(tmp_path, tokens)
    assert nc == 1  # corrupt
