"""MaKaNet configuration (custom hyperparameters)."""

from pathlib import Path

import yaml

MAKANET_CUSTOM_DEFAULTS = yaml.safe_load(Path(__file__).with_name('default.yaml').read_text(encoding='utf-8'))
MAKANET_CUSTOM_KEYS = set(MAKANET_CUSTOM_DEFAULTS)


def validate_seg_bce_weight(value):
    """Check the BCE fraction before training or constructing the loss directly."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise ValueError(f'seg_bce_weight must be a number in [0, 1], got {value!r}')
    return float(value)
