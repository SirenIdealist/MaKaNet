"""The MaKaNet Ultralytics entry class."""

from __future__ import annotations

from ultralytics.yolo.engine.model import TASK_MAP, YOLO

from makanet.engine.predictor import MaKaNetPredictor
from makanet.engine.trainer import MaKaNetTrainer
from makanet.engine.validator import MaKaNetValidator
from makanet.nn.tasks import MaKaNetModel

__all__ = ['MaKaNet']


class MaKaNet(YOLO):
    """``YOLO`` extended with the joint ``makanet`` task."""

    pass


# Ultralytics 8.0.124 dispatches through this module-level map.
TASK_MAP['makanet'] = [MaKaNetModel, MaKaNetTrainer, MaKaNetValidator, MaKaNetPredictor]
