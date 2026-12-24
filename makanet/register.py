"""Extend Ultralytics' configuration so the ``makanet`` task is accepted."""

from __future__ import annotations

import ultralytics.yolo.cfg as _cfg

_TASK = 'makanet'

# dicts -> mutate in place (engine/model.py imported the SAME object)
if _TASK not in _cfg.TASK2DATA:
    _cfg.TASK2DATA[_TASK] = 'coco8-seg.yaml'  # placeholder; users always pass data= explicitly
if _TASK not in _cfg.TASK2MODEL:
    _cfg.TASK2MODEL[_TASK] = 'makanet.yaml'

# tuple -> rebind module global (entrypoint reads the module global at call time)
if _TASK not in _cfg.TASKS:
    _cfg.TASKS = _cfg.TASKS + (_TASK,)
