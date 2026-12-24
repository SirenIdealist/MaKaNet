"""MaKaNet: joint detection, segmentation and keypoint localization on YOLOv8."""

from makanet.utils.compat import apply_compat_shims

apply_compat_shims()

from makanet.nn import tasks as _tasks  # noqa: E402

_tasks.register()

import makanet.register  # noqa: E402,F401  (extends ultralytics.cfg)

from makanet.engine.model import MaKaNet  # noqa: E402
from makanet.nn.modules import MaKaNet as MaKaNetHead  # noqa: E402
from makanet.nn.tasks import MaKaNetModel  # noqa: E402
from makanet.data.dataset import MaKaNetDataset  # noqa: E402
from makanet.utils.loss import MaKaNetLoss  # noqa: E402

__version__ = '0.1.0'

__all__ = [
    'MaKaNet', 'MaKaNetModel', 'MaKaNetHead', 'MaKaNetDataset', 'MaKaNetLoss',
    '__version__',
]
