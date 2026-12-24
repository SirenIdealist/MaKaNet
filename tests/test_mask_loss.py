"""Regression tests for MaKaNet's per-instance BCE–Dice objective."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from makanet.cfg import MAKANET_CUSTOM_DEFAULTS
from makanet.engine.trainer import MaKaNetTrainer
from makanet.utils.loss import MaKaNetLoss
from ultralytics.yolo.cfg import get_cfg
from ultralytics.yolo.v8.detect import DetectionTrainer


def make_loss(**kwargs):
    head = SimpleNamespace(nm=2, kpt_shape=[5, 3], nc=1, no=65, reg_max=16, stride=torch.tensor([8, 16, 32]))
    model = SimpleNamespace(model=[head], args=SimpleNamespace(**kwargs), parameters=lambda: iter([torch.zeros(1)]))
    return MaKaNetLoss(model)


@pytest.mark.parametrize(('override', 'expected'), [(None, 0.75), (0.0, 0.0), (0.25, 0.25)])
def test_training_weight_overrides_config(monkeypatch, override, expected):
    # Exercise Ultralytics' argument validation without creating a run directory.
    def init_args(self, cfg, overrides, _callbacks):
        self.args = get_cfg(cfg, overrides)

    monkeypatch.setattr(DetectionTrainer, '__init__', init_args)
    monkeypatch.setitem(MAKANET_CUSTOM_DEFAULTS, 'seg_bce_weight', 0.75)
    trainer = MaKaNetTrainer(overrides={'seg_bce_weight': override})
    assert make_loss(**vars(trainer.args)).seg_bce_weight == expected


@pytest.mark.parametrize('weight', [None, 0.0, 0.7, 1.0])
def test_mask_loss_and_gradients(weight):
    criterion = make_loss() if weight is None else make_loss(seg_bce_weight=weight)
    weight = 0.4 if weight is None else weight
    # Identity coefficients map each instance to its own prototype. The two boxes
    # cover different areas and include different amounts of foreground.
    pred = torch.eye(2, requires_grad=True)
    proto = torch.tensor([[[1., -2.], [5., 6.]], [[-1., 2.], [0., 1.]]], requires_grad=True)
    target = torch.tensor([[[1., 0.], [1., 1.]], [[1., 0.], [0., 1.]]])
    boxes = torch.tensor([[0., 0., 2., 1.], [0., 0., 2., 2.]])
    loss = criterion.single_mask_loss(target, pred, proto, boxes, torch.tensor([0.5, 1.0]))

    # Independently evaluate each box by slicing, without using crop_mask.
    expected = []
    for logits, gt in [(proto[0, 0], target[0, 0]), (proto[1], target[1])]:
        bce = F.binary_cross_entropy_with_logits(logits, gt)
        p = logits.sigmoid()
        dice = 1 - (2 * (p * gt).sum() + 1e-6) / (p.sum() + gt.sum() + 1e-6)
        expected.append(weight * bce + (1 - weight) * dice)
    assert torch.allclose(loss, torch.stack(expected).mean())
    loss.backward()
    for grad in (pred.grad, proto.grad):
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    assert torch.count_nonzero(proto.grad[0, 1]) == 0
    assert proto.grad[0, 0, 0] < 0 < proto.grad[0, 0, 1]


def test_empty_crop_is_finite():
    proto = torch.zeros(2, 2, 2, requires_grad=True)
    loss = make_loss().single_mask_loss(torch.zeros(1, 2, 2), torch.ones(1, 2), proto,
                                        torch.zeros(1, 4), torch.zeros(1))
    assert loss.item() == 0
    loss.backward()
    assert torch.count_nonzero(proto.grad) == 0


@pytest.mark.parametrize('weight', [-0.1, 1.1, float('nan'), float('inf'), True])
def test_invalid_seg_bce_weight(weight):
    with pytest.raises(ValueError, match='seg_bce_weight'):
        make_loss(seg_bce_weight=weight)
