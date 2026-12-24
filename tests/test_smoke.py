"""End-to-end smoke tests: build, forward, loss, and a 1-epoch train/val round-trip."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

import makanet  # noqa: F401  (bootstrap)
from makanet import MaKaNet
from makanet.nn.modules import MaKaNet as MaKaNetHead

MODEL_YAML = Path(__file__).resolve().parent.parent / 'configs' / 'model' / 'makanet.yaml'


@pytest.fixture(scope='module')
def model():
    return MaKaNet(str(MODEL_YAML), task='makanet')


def test_build_head(model):
    head = model.model.model[-1]
    assert isinstance(head, MaKaNetHead)
    assert list(model.model.stride.tolist()) == [8.0, 16.0, 32.0]
    assert head.nm == 32
    assert head.nk == 15  # kpt_shape [5, 3]


def test_inference_forward(model):
    model.model.eval()
    with torch.no_grad():
        preds = model.model(torch.randn(1, 3, 640, 640))
    assert preds[0].shape[1] == 4 + 1 + 32 + 15  # box + cls + nm + nk
    assert len(preds[1]) == 4
    assert preds[1][-2].ndim == 4  # proto


def test_training_loss(model):
    try:
        from ultralytics.cfg import DEFAULT_CFG_DICT, get_cfg
    except ModuleNotFoundError:
        from ultralytics.yolo.cfg import DEFAULT_CFG_DICT, get_cfg

    model.model.train()
    model.model.args = get_cfg(DEFAULT_CFG_DICT)
    model.model.args.mask_kpt_constraint = 2.0

    bs, H, W = 2, 640, 640
    batch = dict(
        img=torch.randn(bs, 3, H, W),
        cls=torch.tensor([[0.0]]),
        bboxes=torch.tensor([[0.4, 0.4, 0.2, 0.3]]),
        batch_idx=torch.tensor([[0.0]]),
        keypoints=torch.zeros(1, 5, 3),
        masks=torch.zeros(bs, 160, 160),
    )
    batch['keypoints'][0, :, :2] = 0.5
    batch['keypoints'][0, :, 2] = 2.0
    batch['masks'][0, 40:120, 40:120] = 1.0

    total, items = model.model(batch)
    assert items.shape[0] == 7
    assert torch.isfinite(total)


def test_loss_mask_kpt_zero_pos(model):
    from makanet.utils.loss import MaKaNetLoss

    model.model.train()
    try:
        from ultralytics.cfg import DEFAULT_CFG_DICT, get_cfg
    except ModuleNotFoundError:
        from ultralytics.yolo.cfg import DEFAULT_CFG_DICT, get_cfg
    model.model.args = get_cfg(DEFAULT_CFG_DICT)
    loss_fn = MaKaNetLoss(model.model)
    z = loss_fn.mask_kpt_loss(
        pred_kpt=torch.zeros(0, 5, 3),
        pred_mask_coeff=torch.zeros(0, 32),
        proto=torch.zeros(32, 160, 160),
        kpt_mask=torch.zeros(0, 5, dtype=torch.bool),
        stride=torch.zeros(0),
        imgsz=torch.tensor([640, 640]),
    )
    assert float(z) == 0.0
