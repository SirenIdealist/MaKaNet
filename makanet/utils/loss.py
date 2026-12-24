"""MaKaNet multi-task loss: detection + segmentation + keypoints."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.yolo.utils.loss import v8DetectionLoss
from ultralytics.yolo.utils.metrics import OKS_SIGMA
from ultralytics.yolo.utils.ops import crop_mask, xyxy2xywh
from ultralytics.yolo.utils.tal import make_anchors

from makanet.cfg import MAKANET_CUSTOM_DEFAULTS, validate_seg_bce_weight

__all__ = ['MaKaNetLoss']


class _KeypointLoss(nn.Module):
    """OKS-based keypoint loss with the 8.0.124 scalar normalisation factor."""

    def __init__(self, sigmas) -> None:
        super().__init__()
        self.sigmas = sigmas

    def forward(self, pred_kpts, gt_kpts, kpt_mask, area):
        d = (pred_kpts[..., 0] - gt_kpts[..., 0]) ** 2 + (pred_kpts[..., 1] - gt_kpts[..., 1]) ** 2
        kpt_loss_factor = (torch.sum(kpt_mask != 0) + torch.sum(kpt_mask == 0)) / (torch.sum(kpt_mask != 0) + 1e-9)
        e = d / (2 * self.sigmas) ** 2 / (area + 1e-9) / 2
        return kpt_loss_factor * ((1 - torch.exp(-e)) * kpt_mask).mean()


class MaKaNetLoss(v8DetectionLoss):
    """Combined detection + segmentation + keypoint loss for the ``segment_pose`` task."""

    def __init__(self, model, overlap=None):
        super().__init__(model)
        # Mask parameters
        self.nm = model.model[-1].nm
        args = model.args if isinstance(model.args, dict) else vars(model.args)
        self.overlap = args.get('overlap_mask', True) if overlap is None else overlap
        self.seg_bce_weight = validate_seg_bce_weight(
            args.get('seg_bce_weight', MAKANET_CUSTOM_DEFAULTS['seg_bce_weight']))

        # Keypoint parameters
        self.kpt_shape = model.model[-1].kpt_shape
        self.bce_pose = nn.BCEWithLogitsLoss()

        is_pose = self.kpt_shape == [17, 3]
        nkpt = self.kpt_shape[0]
        sigmas = torch.from_numpy(OKS_SIGMA).to(self.device) if is_pose else torch.ones(nkpt, device=self.device) / nkpt
        self.keypoint_loss = _KeypointLoss(sigmas=sigmas)

        # Mask-aware keypoint constraint weight (cfg key ``mask_kpt_constraint``).
        self.mask_kpt_weight = args.get('mask_kpt_constraint', MAKANET_CUSTOM_DEFAULTS['mask_kpt_constraint'])

        # Optional visualization hook (nulled for pickling). No-op when unset.
        self.mask_viz_hook = None

    def register_visualization_hook(self, hook, trainer=None):
        """Attach an optional :class:`~makanet.utils.visualize.MaskKptVisualizer` hook."""
        self.mask_viz_hook = hook

    def __getstate__(self):
        state = self.__dict__.copy()
        state['mask_viz_hook'] = None  # hooks may hold deques / trainer refs (unpicklable)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)

    def __call__(self, preds, batch):
        loss = torch.zeros(7, device=self.device)  # box, seg, cls, dfl, pose, kobj, mask_kpt
        feats, pred_masks, proto, pred_kpts = preds if len(preds) == 4 else preds[1]
        batch_size, _, mask_h, mask_w = proto.shape

        # 1) concat multi-scale feats -> (B, no, N) -> split box-dist / cls
        pred_distri, pred_scores = torch.cat([xi.view(feats[0].shape[0], self.no, -1) for xi in feats], 2).split(
            (self.reg_max * 4, self.nc), 1)
        pred_scores = pred_scores.permute(0, 2, 1).contiguous()
        pred_distri = pred_distri.permute(0, 2, 1).contiguous()
        pred_masks = pred_masks.permute(0, 2, 1).contiguous()
        pred_kpts = pred_kpts.permute(0, 2, 1).contiguous()

        dtype = pred_scores.dtype
        imgsz = torch.tensor(feats[0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]
        anchor_points, stride_tensor = make_anchors(feats, self.stride, 0.5)

        # 2) targets preprocess
        try:
            batch_idx = batch['batch_idx'].view(-1, 1)
            targets = torch.cat((batch_idx, batch['cls'].view(-1, 1), batch['bboxes']), 1)
            targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
            gt_labels, gt_bboxes = targets.split((1, 4), 2)
            mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0)
        except RuntimeError as e:
            raise TypeError('ERROR ❌ segment_pose dataset incorrectly formatted or not a segment_pose dataset.\n'
                            'Verify your dataset is a correctly formatted segment_pose dataset with '
                            'kpt_shape in the data yaml.') from e

        # 3) decode
        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)
        pred_kpts = self.kpts_decode(anchor_points, pred_kpts.view(batch_size, -1, *self.kpt_shape))

        # 4) one shared TaskAlignedAssigner assignment for all task heads
        _, target_bboxes, target_scores, fg_mask, target_gt_idx = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels, gt_bboxes, mask_gt)

        target_scores_sum = max(target_scores.sum(), 1)

        # 5) cls loss
        loss[2] = self.bce(pred_scores, target_scores.to(dtype)).sum() / target_scores_sum

        # 6) bbox + mask + pose + mask_kpt
        if fg_mask.sum():
            loss[0], loss[3] = self.bbox_loss(
                pred_distri, pred_bboxes, anchor_points,
                target_bboxes / stride_tensor,  # non-in-place: keep pixel-scale bboxes for the mask branch
                target_scores, target_scores_sum, fg_mask)

            masks = batch['masks'].to(self.device).float()
            if tuple(masks.shape[-2:]) != (mask_h, mask_w):
                masks = F.interpolate(masks[None], (mask_h, mask_w), mode='nearest')[0]

            keypoints = batch['keypoints'].to(self.device).float().clone()
            keypoints[..., 0] *= imgsz[1]
            keypoints[..., 1] *= imgsz[0]

            for i in range(batch_size):
                if fg_mask[i].sum():
                    mask_idx = target_gt_idx[i][fg_mask[i]]

                    # --- mask loss ---
                    if self.overlap:
                        gt_mask = torch.where(masks[[i]] == (mask_idx + 1).view(-1, 1, 1), 1.0, 0.0)
                    else:
                        gt_mask = masks[batch_idx.view(-1) == i][mask_idx]

                    xyxyn = target_bboxes[i][fg_mask[i]] / imgsz[[1, 0, 1, 0]]
                    marea = xyxy2xywh(xyxyn)[:, 2:].prod(1)
                    mxyxy = xyxyn * torch.tensor([mask_w, mask_h, mask_w, mask_h], device=self.device)
                    loss[1] += self.single_mask_loss(gt_mask, pred_masks[i][fg_mask[i]], proto[i], mxyxy, marea)

                    # --- pose loss ---
                    idx = target_gt_idx[i][fg_mask[i]]
                    gt_kpt = keypoints[batch_idx.view(-1) == i][idx]
                    gt_kpt[..., 0] /= stride_tensor[fg_mask[i]]
                    gt_kpt[..., 1] /= stride_tensor[fg_mask[i]]

                    area = xyxy2xywh((target_bboxes / stride_tensor)[i][fg_mask[i]])[:, 2:].prod(1, keepdim=True)
                    pred_kpt = pred_kpts[i][fg_mask[i]]
                    if gt_kpt.shape[-1] == 3:
                        kpt_mask = gt_kpt[..., 2] != 0
                    else:
                        kpt_mask = torch.full_like(gt_kpt[..., 0], True)

                    loss[4] += self.keypoint_loss(pred_kpt, gt_kpt, kpt_mask, area)

                    if pred_kpt.shape[-1] == 3:
                        loss[5] += self.bce_pose(pred_kpt[..., 2], kpt_mask.float())

                    # --- mask-aware keypoint consistency loss ---
                    loss[6] += self.mask_kpt_loss(
                        pred_kpt=pred_kpt,
                        pred_mask_coeff=pred_masks[i][fg_mask[i]],
                        proto=proto[i],
                        kpt_mask=kpt_mask,
                        stride=stride_tensor[fg_mask[i]],
                        imgsz=imgsz,
                        mask_h=mask_h, mask_w=mask_w)
                else:
                    loss[1] += (proto * 0).sum() + (pred_masks * 0).sum()  # DDP graph guard
        else:
            loss[1] += (proto * 0).sum() + (pred_masks * 0).sum()

        # 7) gains
        loss[0] *= self.hyp.box
        loss[1] *= self.hyp.box / batch_size
        loss[2] *= self.hyp.cls
        loss[3] *= self.hyp.dfl
        loss[4] *= self.hyp.pose / batch_size
        loss[5] *= self.hyp.kobj / batch_size
        loss[6] *= self.mask_kpt_weight / batch_size

        return loss.sum() * batch_size, loss.detach()

    def single_mask_loss(self, gt_mask, pred, proto, xyxy, area):
        """Average the weighted BCE and soft Dice losses over positive instances."""
        pred_mask = (pred @ proto.view(self.nm, -1)).view(-1, *proto.shape[1:])
        weight = self.seg_bce_weight
        if weight > 0:
            # Preserve the original YOLO box-area normalization for BCE only.
            pixel_loss = F.binary_cross_entropy_with_logits(pred_mask, gt_mask, reduction='none')
            bce = (crop_mask(pixel_loss, xyxy).mean(dim=(1, 2)) / area.clamp_min(1e-7)).mean()
            if weight == 1:
                return bce

        # Crop probabilities, not logits, so pixels outside the box contribute zero.
        prob = crop_mask(pred_mask.float().sigmoid(), xyxy)
        target = crop_mask(gt_mask, xyxy)
        intersection = (prob * target).sum(dim=(1, 2))
        total = prob.sum(dim=(1, 2)) + target.sum(dim=(1, 2))
        smooth = 1e-6
        dice = (1 - (2 * intersection + smooth) / (total + smooth)).mean()
        return dice if weight == 0 else weight * bce + (1 - weight) * dice

    @staticmethod
    def kpts_decode(anchor_points, pred_kpts):
        """Decode keypoints from grid-relative to stride-unit coordinates."""
        y = pred_kpts.clone()
        y[..., :2] *= 2.0
        y[..., 0] += anchor_points[:, [0]] - 0.5
        y[..., 1] += anchor_points[:, [1]] - 0.5
        return y

    def mask_kpt_loss(self, pred_kpt, pred_mask_coeff, proto, kpt_mask, stride, imgsz,
                      mask_h=160, mask_w=160):
        """Mask-aware keypoint loss.

        """
        n_pos = pred_kpt.shape[0]
        if n_pos == 0:
            return torch.tensor(0.0, device=pred_kpt.device)

        # 1) reconstruct predicted mask (logits -> probability) for this image's positives
        pred_mask_logits = (pred_mask_coeff @ proto.view(self.nm, -1)).view(n_pos, mask_h, mask_w)
        pred_mask_prob = pred_mask_logits.sigmoid()

        # optional visualization capture (no-op unless a hook is attached)
        if self.mask_viz_hook is not None:
            self.mask_viz_hook.capture_batch_data(
                pred_mask_logits=pred_mask_logits, pred_mask_coeff=pred_mask_coeff,
                proto=proto, pred_kpt=pred_kpt, kpt_mask=kpt_mask, stride=stride,
                imgsz=imgsz, n_pos=n_pos)

        # 2) decode predicted keypoints: grid -> pixel -> normalized -> mask px
        kpt_x = pred_kpt[..., 0]
        kpt_y = pred_kpt[..., 1]
        if stride.dim() == 1:
            stride = stride.view(-1, 1)

        kpt_x_pixel = kpt_x * stride
        kpt_y_pixel = kpt_y * stride
        kpt_x_norm = kpt_x_pixel / imgsz[1]
        kpt_y_norm = kpt_y_pixel / imgsz[0]
        kpt_x_mask = torch.clamp(kpt_x_norm * mask_w, 0, mask_w - 1)
        kpt_y_mask = torch.clamp(kpt_y_norm * mask_h, 0, mask_h - 1)
        kpt_x_n = (kpt_x_mask / (mask_w - 1)) * 2 - 1
        kpt_y_n = (kpt_y_mask / (mask_h - 1)) * 2 - 1

        # 3) bilinear-sample the predicted mask probability at each keypoint
        grid = torch.stack([kpt_x_n, kpt_y_n], dim=-1).unsqueeze(2)  # (n_pos, nkpt, 1, 2)
        pred_mask_prob_expanded = pred_mask_prob.unsqueeze(1)        # (n_pos, 1, H, W)
        sampled = F.grid_sample(pred_mask_prob_expanded, grid,
                                mode='bilinear', padding_mode='zeros', align_corners=True)
        mask_values = sampled.squeeze(1).squeeze(2)  # (n_pos, nkpt)

        # 4) penalty = 1 - mask_prob at keypoint, averaged over valid keypoints
        penalty = 1.0 - mask_values
        valid_mask = kpt_mask.float()
        return (penalty * valid_mask).sum() / (valid_mask.sum() + 1e-9)
