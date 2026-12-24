"""MaKaNet joint prediction head.

"""

from __future__ import annotations

import torch
import torch.nn as nn

from ultralytics.nn.modules.conv import Conv
from ultralytics.nn.modules.head import Segment

__all__ = ["MaKaNet"]


class MaKaNet(Segment):
    """Joint detection, instance segmentation and keypoint prediction head."""

    def __init__(self, nc=80, kpt_shape=(17, 3), nm=32, npr=256, ch=()):
        super().__init__(nc, nm, npr, ch)
        self.kpt_shape = tuple(int(x) for x in kpt_shape)
        if len(self.kpt_shape) != 2 or self.kpt_shape[0] <= 0 or self.kpt_shape[1] not in (2, 3):
            raise ValueError("kpt_shape must be [num_keypoints, 2 or 3]")
        self.nk = self.kpt_shape[0] * self.kpt_shape[1]
        c5 = max(ch[0] // 4, self.nk)
        self.cv5 = nn.ModuleList(
            nn.Sequential(Conv(c, c5, 3), Conv(c5, c5, 3), nn.Conv2d(c5, self.nk, 1))
            for c in ch
        )

    def forward(self, x):
        """Return raw branch outputs for training and decoded outputs for inference."""
        proto = self.proto(x[0])
        bs = proto.shape[0]
        mask_coeff = torch.cat(
            [self.cv4[i](x[i]).view(bs, self.nm, -1) for i in range(self.nl)], dim=2
        )
        keypoint_logits = torch.cat(
            [self.cv5[i](x[i]).view(bs, self.nk, -1) for i in range(self.nl)], dim=2
        )
        features = self.detect(self, x)
        if self.training:
            return features, mask_coeff, proto, keypoint_logits

        keypoints = self.kpts_decode(keypoint_logits)
        if self.export:
            return torch.cat([features, mask_coeff, keypoints], dim=1), proto
        return torch.cat([features[0], mask_coeff, keypoints], dim=1), (
            features[1], mask_coeff, proto, keypoint_logits
        )

    def kpts_decode(self, keypoints):
        """Decode grid-relative keypoints to input-image pixel coordinates."""
        ndim = self.kpt_shape[1]
        out = keypoints.clone()
        if ndim == 3:
            out[:, 2::3].sigmoid_()
        out[:, 0::ndim] = (out[:, 0::ndim] * 2 + (self.anchors[0] - 0.5)) * self.strides
        out[:, 1::ndim] = (out[:, 1::ndim] * 2 + (self.anchors[1] - 0.5)) * self.strides
        return out

