"""Runtime compatibility shims for running ultralytics 8.0.124 on modern stacks."""

from __future__ import annotations

import numpy as np
import torch

from ultralytics.yolo.utils.checks import check_suffix
from ultralytics.yolo.utils.downloads import attempt_download_asset

__all__ = ['apply_compat_shims']


def _patched_torch_safe_load(weight):
    """``torch_safe_load`` equivalent that forces ``weights_only=False``."""
    check_suffix(file=weight, suffix='.pt')
    file = attempt_download_asset(weight)  # search and download if weight does not exist locally
    return torch.load(file, map_location='cpu', weights_only=False), file


def apply_compat_shims():
    """Apply the torch and numpy compatibility shims (idempotent)."""
    import ultralytics.nn.tasks as _ultra_tasks

    # numpy >= 2.0 removed np.trapz; ultralytics.yolo.utils.metrics.ap_per_class calls it.
    if not hasattr(np, 'trapz'):
        np.trapz = np.trapezoid

    # torch >= 2.6 defaults to weights_only=True. ultralytics 8.0.124 never passes the flag
    # and loads full nn.Module graphs from several places (torch_safe_load, attempt_load_*,
    # strip_optimizer, resume). Restore the pre-2.6 default process-wide, then also patch the
    # primary model-load entry point explicitly for clarity.
    if not getattr(torch.load, '_makanet_compat', False):
        original_torch_load = torch.load

        def compatible_torch_load(*args, **kwargs):
            kwargs.setdefault('weights_only', False)
            return original_torch_load(*args, **kwargs)

        compatible_torch_load._makanet_compat = True
        torch.load = compatible_torch_load
    _ultra_tasks.torch_safe_load = _patched_torch_safe_load
