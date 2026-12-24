"""Plotting overrides for the ``segment_pose`` task."""

from __future__ import annotations

import contextlib
import math
from pathlib import Path

import cv2
import numpy as np
import torch

from ultralytics.yolo.utils import LOGGER, ops
from ultralytics.yolo.utils.plotting import Annotator, Colors, plot_results as _upstream_plot_results

__all__ = ['pose_palette', 'MaKaNetAnnotator', 'plot_images', 'plot_results']


# 21-colour palette (upstream COCO palette is 20); chosen so keypoints stand out against
# green/red plant scenes. The 21st entry is currently unused but kept for parity.
pose_palette = np.array([
    [128, 0, 128], [75, 0, 130], [0, 0, 0], [238, 130, 238], [0, 0, 255], [0, 255, 255],
    [255, 0, 255], [0, 128, 128], [255, 20, 147], [148, 0, 211], [25, 25, 112],
    [218, 112, 214], [0, 191, 255], [138, 43, 226], [60, 179, 113], [72, 61, 139],
    [238, 130, 238], [0, 139, 139], [106, 90, 205], [255, 105, 97], [175, 238, 238],
], dtype=np.uint8)


class MaKaNetAnnotator(Annotator):
    """Annotator using the MaKaNet keypoint palette.
    """

    def __init__(self, im, line_width=None, font_size=None, font='Arial.ttf', pil=False, example='abc'):
        super().__init__(im, line_width=line_width, font_size=font_size, font=font, pil=pil, example=example)
        self.limb_color = pose_palette[[9, 9, 9, 9, 7, 7, 7, 0, 0, 0, 0, 0, 16, 16, 16, 16, 16, 16, 16]]
        self.kpt_color = pose_palette[[16, 16, 16, 16, 16, 0, 0, 0, 0, 0, 0, 9, 9, 9, 9, 9, 9]]


def plot_images(images,
                batch_idx,
                cls,
                bboxes=np.zeros(0, dtype=np.float32),
                masks=np.zeros(0, dtype=np.uint8),
                kpts=np.zeros((0, 51), dtype=np.float32),
                paths=None,
                fname='images.jpg',
                names=None,
                on_plot=None):
    """Plot an image grid with labels, drawing keypoints on top of masks."""
    if isinstance(images, torch.Tensor):
        images = images.cpu().float().numpy()
    if isinstance(cls, torch.Tensor):
        cls = cls.cpu().numpy()
    if isinstance(bboxes, torch.Tensor):
        bboxes = bboxes.cpu().numpy()
    if isinstance(masks, torch.Tensor):
        masks = masks.cpu().numpy().astype(int)
    if isinstance(kpts, torch.Tensor):
        kpts = kpts.cpu().numpy()
    if isinstance(batch_idx, torch.Tensor):
        batch_idx = batch_idx.cpu().numpy()

    max_size = 1920  # max image size
    max_subplots = 16  # max image subplots, i.e. 4x4
    bs, _, h, w = images.shape
    bs = min(bs, max_subplots)
    ns = np.ceil(bs ** 0.5)
    if np.max(images[0]) <= 1:
        images *= 255  # de-normalise (optional)

    mosaic = np.full((int(ns * h), int(ns * w), 3), 255, dtype=np.uint8)
    for i, im in enumerate(images):
        if i == max_subplots:
            break
        x, y = int(w * (i // ns)), int(h * (i % ns))
        im = im.transpose(1, 2, 0)
        mosaic[y:y + h, x:x + w, :] = im

    scale = max_size / ns / max(h, w)
    if scale < 1:
        h = math.ceil(scale * h)
        w = math.ceil(scale * w)
        mosaic = cv2.resize(mosaic, tuple(int(x * ns) for x in (w, h)))

    fs = int((h + w) * ns * 0.01)
    annotator = MaKaNetAnnotator(mosaic, line_width=round(fs / 10), font_size=fs, pil=True, example=names)
    colors = Colors()
    for i in range(i + 1):
        x, y = int(w * (i // ns)), int(h * (i % ns))
        annotator.rectangle([x, y, x + w, y + h], None, (255, 255, 255), width=2)
        if paths:
            annotator.text((x + 5, y + 5), text=Path(paths[i]).name[:40], txt_color=(220, 220, 220))
        if len(cls) > 0:
            idx = batch_idx == i
            classes = cls[idx].astype('int')

            boxes = None
            labels = False
            conf = None
            if len(bboxes):
                boxes = ops.xywh2xyxy(bboxes[idx, :4]).T
                labels = bboxes.shape[1] == 4
                conf = None if labels else bboxes[idx, 4]
                if boxes.shape[1]:
                    if boxes.max() <= 1.01:
                        boxes[[0, 2]] *= w
                        boxes[[1, 3]] *= h
                    elif scale < 1:
                        boxes *= scale
                boxes[[0, 2]] += x
                boxes[[1, 3]] += y
                for j, box in enumerate(boxes.T.tolist()):
                    c = classes[j]
                    color = colors(c)
                    c = names.get(c, c) if names else c
                    if labels or conf[j] > 0.25:
                        label = f'{c}' if labels else f'{c} {conf[j]:.1f}'
                        annotator.box_label(box, label, color=color)
            elif len(classes):
                for c in classes:
                    color = colors(c)
                    c = names.get(c, c) if names else c
                    annotator.text((x, y), f'{c}', txt_color=color, box_style=True)

            # Plot masks (before keypoints)
            if len(masks):
                if idx.shape[0] == masks.shape[0]:  # overlap_masks=False
                    image_masks = masks[idx]
                else:  # overlap_masks=True
                    image_masks = masks[[i]]
                    nl = idx.sum()
                    index = np.arange(nl).reshape((nl, 1, 1)) + 1
                    image_masks = np.repeat(image_masks, nl, axis=0)
                    image_masks = np.where(image_masks == index, 1.0, 0.0)

                im = np.asarray(annotator.im).copy()
                for j, box in enumerate(boxes.T.tolist()):
                    if labels or conf[j] > 0.25:
                        color = colors(classes[j])
                        mh, mw = image_masks[j].shape
                        if mh != h or mw != w:
                            mask = cv2.resize(image_masks[j].astype(np.uint8), (w, h)).astype(bool)
                        else:
                            mask = image_masks[j].astype(bool)
                        with contextlib.suppress(Exception):
                            im[y:y + h, x:x + w, :][mask] = im[y:y + h, x:x + w, :][mask] * 0.4 + np.array(color) * 0.6
                annotator.fromarray(im)

            # Plot keypoints (after masks, so they are drawn on top)
            if len(kpts):
                kpts_ = kpts[idx].copy()
                if len(kpts_):
                    if kpts_[..., 0].max() <= 1.01 or kpts_[..., 1].max() <= 1.01:
                        kpts_[..., 0] *= w
                        kpts_[..., 1] *= h
                    elif scale < 1:
                        kpts_ *= scale
                kpts_[..., 0] += x
                kpts_[..., 1] += y
                for j in range(len(kpts_)):
                    if labels or conf[j] > 0.25:
                        annotator.kpts(kpts_[j])
    annotator.im.save(fname)
    if on_plot:
        on_plot(fname)


def plot_results(file='path/to/results.csv', dir='', segment_pose=False, **kwargs):
    """Plot training results; ``segment_pose=True`` uses the 26-column MTL layout."""
    if segment_pose:
        _plot_results_segment_pose(file, dir, kwargs.get('on_plot'))
    else:
        _upstream_plot_results(file=file, dir=dir, **kwargs)


def _plot_results_segment_pose(file, dir='', on_plot=None):
    """Plot a segment_pose results.csv (7 train + 12 metric + 7 val columns)."""
    import matplotlib.pyplot as plt
    import pandas as pd
    from scipy.ndimage import gaussian_filter1d

    save_dir = Path(file).parent if file else Path(dir)
    fig, ax = plt.subplots(2, 13, figsize=(26, 6), tight_layout=True)
    index = list(range(1, 27))  # columns 1..26 (epoch is column 0)
    ax = ax.ravel()
    files = list(save_dir.glob('results*.csv'))
    assert len(files), f'No results.csv files found in {save_dir.resolve()}, nothing to plot.'
    for f in files:
        try:
            data = pd.read_csv(f)
            s = [x.strip() for x in data.columns]
            x = data.values[:, 0]
            for i, j in enumerate(index):
                y = data.values[:, j].astype('float')
                ax[i].plot(x, y, marker='.', label=f.stem, linewidth=2, markersize=8)
                ax[i].plot(x, gaussian_filter1d(y, sigma=3), ':', label='smooth', linewidth=2)
                ax[i].set_title(s[j], fontsize=12)
        except Exception as e:
            LOGGER.warning(f'WARNING: Plotting error for {f}: {e}')
    ax[1].legend()
    fname = save_dir / 'results.png'
    fig.savefig(fname, dpi=200)
    plt.close()
    if on_plot:
        on_plot(fname)
