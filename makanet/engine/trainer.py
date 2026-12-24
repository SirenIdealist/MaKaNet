from __future__ import annotations

from copy import copy

from ultralytics.yolo.cfg import cfg2dict
from ultralytics.yolo.utils import DEFAULT_CFG, RANK
from ultralytics.yolo.utils.torch_utils import de_parallel
from ultralytics.yolo.v8.detect import DetectionTrainer

from makanet.cfg import MAKANET_CUSTOM_DEFAULTS, MAKANET_CUSTOM_KEYS, validate_seg_bce_weight
from makanet.data.build import build_yolo_dataset
from makanet.engine.validator import MaKaNetValidator
from makanet.nn.tasks import MaKaNetModel
from makanet.utils.plotting import plot_images, plot_results

__all__ = ['MaKaNetTrainer']


class MaKaNetTrainer(DetectionTrainer):
    """Trainer for the ``segment_pose`` multi-task (bbox + mask + keypoints)."""

    def __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks=None):
        overrides = dict(overrides or {})
        overrides['task'] = 'makanet'

        # Extend this trainer's config before Ultralytics validates overrides and saves args.yaml.
        cfg = {**MAKANET_CUSTOM_DEFAULTS, **cfg2dict(cfg)}
        for key in MAKANET_CUSTOM_KEYS:
            if overrides.get(key) is None:
                overrides.pop(key, None)
        overrides['seg_bce_weight'] = validate_seg_bce_weight(overrides.get('seg_bce_weight', cfg['seg_bce_weight']))
        super().__init__(cfg, overrides, _callbacks)

    def get_model(self, cfg=None, weights=None, verbose=True):
        """Return a :class:`MaKaNetModel` initialized with config and weights."""
        model = MaKaNetModel(cfg, ch=3, nc=self.data['nc'],
                                      data_kpt_shape=self.data['kpt_shape'],
                                      verbose=verbose and RANK == -1)
        if weights:
            model.load(weights)
        return model

    def set_model_attributes(self):
        """Attach nc, names, kpt_shape and hyperparameters to the model."""
        super().set_model_attributes()
        self.model.kpt_shape = self.data['kpt_shape']

    def build_dataset(self, img_path, mode='train', batch=None):
        """Build a MaKaNet segment_pose dataset."""
        gs = max(int(de_parallel(self.model).stride.max() if self.model else 0), 32)
        return build_yolo_dataset(self.args, img_path, batch, self.data, mode=mode, rect=mode == 'val', stride=gs)

    def get_validator(self):
        """Return an instance of :class:`MaKaNetValidator`."""
        self.loss_names = 'box_loss', 'seg_loss', 'cls_loss', 'dfl_loss', 'pose_loss', 'kobj_loss', 'mask_kpt_loss'
        return MaKaNetValidator(self.test_loader, save_dir=self.save_dir, args=copy(self.args))

    def progress_string(self):
        """Progress bar string with the 7 loss columns."""
        max_len = max(len(name) for name in self.loss_names)
        col_width = max(max_len + 1, 12)
        return ('\n' + f'%{col_width}s' * (4 + len(self.loss_names))) % \
            ('Epoch', 'GPU_mem', *self.loss_names, 'Instances', 'Size')

    def plot_training_samples(self, batch, ni):
        """Plot training sample images with boxes, masks and keypoints."""
        plot_images(batch['img'],
                    batch['batch_idx'],
                    batch['cls'].squeeze(-1),
                    batch['bboxes'],
                    batch['masks'],
                    kpts=batch['keypoints'],
                    paths=batch['im_file'],
                    fname=self.save_dir / f'train_batch{ni}.jpg',
                    on_plot=self.on_plot)

    def plot_metrics(self):
        """Plot training/validation metrics."""
        plot_results(file=self.csv, segment_pose=True, on_plot=self.on_plot)

