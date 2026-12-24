"""Dataset construction for the joint MaKaNet task."""

from __future__ import annotations

from ultralytics.yolo.utils import colorstr

from makanet.data.dataset import MaKaNetDataset

__all__ = ['build_yolo_dataset']


def build_yolo_dataset(cfg, img_path, batch, data, mode='train', rect=False, stride=32):
    """Build a MaKaNet dataset.
    """
    return MaKaNetDataset(
        img_path=img_path,
        imgsz=cfg.imgsz,
        batch_size=batch,
        augment=mode == 'train',  # augmentation
        hyp=cfg,  # hyperparameters
        rect=cfg.rect or rect,  # rectangular batches
        cache=cfg.cache or None,
        single_cls=cfg.single_cls or False,
        stride=int(stride),
        pad=0.0 if mode == 'train' else 0.5,
        prefix=colorstr(f'{mode}: '),
        use_segments=cfg.task == 'segment',
        use_keypoints=cfg.task == 'pose',
        use_segments_keypoints=cfg.task == 'makanet',
        classes=cfg.classes,
        data=data,
        fraction=cfg.fraction if mode == 'train' else 1.0)
