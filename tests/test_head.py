"""Tests for the MaKaNet head and mask prototypes."""

from __future__ import annotations

import torch

from makanet.nn.modules import MaKaNet


def _make_head(nc=1, kpt_shape=(5, 3), ch=(64, 128, 256), nm=32, npr=256):
    return MaKaNet(nc=nc, kpt_shape=kpt_shape, nm=nm, npr=npr, ch=ch)


def test_training_output_shapes():
    head = _make_head().train()
    x = [torch.randn(2, 64, 80, 80), torch.randn(2, 128, 40, 40), torch.randn(2, 256, 20, 20)]
    out = head(x)
    assert len(out) == 4
    feats, mc, proto, kpt = out
    assert len(feats) == 3
    assert mc.shape == (2, 32, 8400)  # nm, N
    assert proto.shape == (2, 32, 160, 160)  # nm (Proto output), Hp, Wp
    assert kpt.shape == (2, 15, 8400)  # nk, N


def test_inference_output_shapes():
    head = _make_head().eval()
    x = [torch.randn(1, 64, 80, 80), torch.randn(1, 128, 40, 40), torch.randn(1, 256, 20, 20)]
    with torch.no_grad():
        preds = head(x)
    assert preds[0].shape == (1, 4 + 1 + 32 + 15, 8400)
    assert len(preds[1]) == 4
    assert preds[1][-2].shape == (1, 32, 160, 160)
