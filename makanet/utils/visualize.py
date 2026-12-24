"""Visualization utilities for the mask-aware keypoint loss and feature maps."""

from __future__ import annotations

import contextlib
from pathlib import Path

import numpy as np

__all__ = ['MaskKptVisualizer', 'FeatureMapExtractor']


def _safe_numpy(t):
    """Move a tensor to float32 CPU and return a numpy array (idempotent)."""
    if isinstance(t, np.ndarray):
        return t
    if t is None:
        return None
    return t.detach().float().cpu().numpy()


class MaskKptVisualizer:
    """Captures mask/keypoint tensors from the loss and renders overlays."""

    def __init__(self, save_dir='runs/mask_kpt_vis', last_n_epochs=10):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.last_n_epochs = last_n_epochs
        self._epoch = 0
        self._buffer = []

    def set_epoch(self, epoch):
        self._epoch = epoch

    def capture_batch_data(self, **kwargs):
        """Store a bounded queue of per-image mask/keypoint captures (called by the loss)."""
        pred_mask_logits = kwargs.get('pred_mask_logits')
        pred_kpt = kwargs.get('pred_kpt')
        kpt_mask = kwargs.get('kpt_mask')
        if pred_mask_logits is None:
            return
        # keep a bounded, decoupled copy (detached) for later rendering
        self._buffer.append({
            'pred_mask': _safe_numpy(pred_mask_logits.detach().sigmoid()),
            'pred_kpt': _safe_numpy(pred_kpt),
            'kpt_mask': _safe_numpy(kpt_mask),
        })
        if len(self._buffer) > self.last_n_epochs:
            self._buffer.pop(0)

    def on_train_epoch_end(self, trainer):
        self.set_epoch(getattr(trainer, 'epoch', self._epoch))
        self.render()

    def on_train_end(self, trainer):
        self.render()

    def render(self):
        """Render the most recent captured sample to an image (headless-safe)."""
        if not self._buffer:
            return
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        sample = self._buffer[-1]
        mask = sample['pred_mask']
        kpts = sample['pred_kpt']
        kpt_mask = sample['kpt_mask']

        # take the first positive instance
        if mask.ndim == 3:
            mask = mask[0]
        if kpts is not None and kpts.ndim == 3:
            kpts = kpts[0]
            if kpt_mask is not None and kpt_mask.ndim == 2:
                kpt_mask = kpt_mask[0]
        elif kpts is not None and kpts.ndim == 2:
            kpts = kpts

        h, w = mask.shape
        fig, ax = plt.subplots(1, 1, figsize=(6, 6))
        ax.imshow(mask, cmap='viridis', vmin=0, vmax=1)
        if kpts is not None and len(kpts):
            xs = kpts[:, 0] * w
            ys = kpts[:, 1] * h
            vis = kpt_mask.astype(bool) if kpt_mask is not None else np.ones_like(xs, dtype=bool)
            ax.scatter(xs[vis], ys[vis], c='red', s=24, marker='x')
        ax.set_title(f'mask @ epoch {self._epoch}')
        ax.axis('off')
        with contextlib.suppress(Exception):
            fig.savefig(self.save_dir / f'mask_kpt_epoch{self._epoch:04d}.png', dpi=150, bbox_inches='tight')
        plt.close(fig)


class FeatureMapExtractor:
    """Register forward hooks on named modules and dump feature maps to disk."""

    def __init__(self, model, save_dir='runs/features'):
        self.model = model
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self._handles = []

    def register(self, layer_names):
        named = dict(self.model.model.named_modules()) if hasattr(self.model, 'model') else dict(self.model.named_modules())
        for name in layer_names:
            if name in named:
                self._handles.append(named[name].register_forward_hook(self._hook(name)))

    def _hook(self, name):
        def fn(module, inp, out):
            self._last = (name, out)
        return fn

    def remove(self):
        for h in self._handles:
            h.remove()
        self._handles = []

    def save_last(self, tag='feat'):
        if not hasattr(self, '_last'):
            return
        name, out = self._last
        arr = _safe_numpy(out)
        if arr.ndim == 4:
            arr = arr[0]
        np.save(self.save_dir / f'{tag}_{name.replace(".", "_")}.npy', arr)
