""" Multi-task dataset: combined detection + segmentation + keypoint labels."""

from __future__ import annotations

from itertools import repeat
from multiprocessing.pool import ThreadPool
from pathlib import Path

import numpy as np

from tqdm import tqdm as TQDM
from ultralytics.yolo.data.dataset import YOLODataset
from ultralytics.yolo.data.utils import HELP_URL, get_hash
from ultralytics.yolo.utils import LOGGER, NUM_THREADS, is_dir_writeable


def save_dataset_cache_file(prefix, path, x):
    """Write an 8.0.124-compatible label cache."""
    x['version'] = YOLODataset.cache_version
    if is_dir_writeable(path.parent):
        if path.exists():
            path.unlink()
        np.save(str(path), x)
        path.with_suffix('.cache.npy').rename(path)
        LOGGER.info(f'{prefix}New cache created: {path}')
    else:
        LOGGER.warning(f'{prefix}WARNING ⚠️ Cache directory {path.parent} is not writeable, cache not saved.')

from makanet.data.utils import verify_image_label_seg_pose

__all__ = ['MaKaNetDataset']


class MaKaNetDataset(YOLODataset):
    """YOLO-format Dataset for multi-task (bbox + instance mask + keypoints).
    """

    def __init__(self, *args, data=None, use_segments=False, use_keypoints=False,
                 use_segments_keypoints=False, **kwargs):
        self.use_segments = use_segments or use_segments_keypoints
        self.use_keypoints = use_keypoints or use_segments_keypoints
        self.use_segments_keypoints = use_segments_keypoints
        self.data = data
        # Bypass YOLODataset.__init__ (and its mutual-exclusion assert) -> BaseDataset.__init__.
        super(YOLODataset, self).__init__(*args, **kwargs)

    def cache_labels(self, path=Path('./labels.cache')):
        """Cache labels, using the combined seg+pose parser when the task is segment_pose."""
        if not self.use_segments_keypoints:
            return super().cache_labels(path)

        x = {'labels': []}
        nm, nf, ne, nc, msgs = 0, 0, 0, 0, []
        desc = f'{self.prefix}Scanning {path.parent / path.stem}...'
        total = len(self.im_files)
        nkpt, ndim = self.data.get('kpt_shape', (0, 0))
        if nkpt <= 0 or ndim not in (2, 3):
            raise ValueError("'kpt_shape' in data.yaml missing or incorrect. Should be a list with [number of "
                             "keypoints, number of dims (2 for x,y or 3 for x,y,visible)], i.e. 'kpt_shape: [17, 3]'")

        with ThreadPool(NUM_THREADS) as pool:
            results = pool.imap(func=verify_image_label_seg_pose,
                                iterable=zip(self.im_files, self.label_files, repeat(self.prefix),
                                             repeat(self.use_keypoints), repeat(len(self.data['names'])),
                                             repeat(nkpt), repeat(ndim)))
            pbar = TQDM(results, desc=desc, total=total)
            for im_file, lb, shape, segments, keypoint, nm_f, nf_f, ne_f, nc_f, msg in pbar:
                nm += nm_f
                nf += nf_f
                ne += ne_f
                nc += nc_f
                if im_file:
                    x['labels'].append(dict(
                        im_file=im_file,
                        shape=shape,
                        cls=lb[:, 0:1],  # n, 1
                        bboxes=lb[:, 1:],  # n, 4
                        segments=segments,
                        keypoints=keypoint,
                        normalized=True,
                        bbox_format='xywh'))
                if msg:
                    msgs.append(msg)
                pbar.desc = f'{desc} {nf} images, {nm + ne} backgrounds, {nc} corrupt'
            pbar.close()

        if msgs:
            LOGGER.info('\n'.join(msgs))
        if nf == 0:
            LOGGER.warning(f'{self.prefix}WARNING ⚠️ No labels found in {path}. {HELP_URL}')
        x['hash'] = get_hash(self.label_files + self.im_files)
        x['results'] = nf, nm, ne, nc, len(self.im_files)
        x['msgs'] = msgs  # warnings
        save_dataset_cache_file(self.prefix, path, x)
        return x
