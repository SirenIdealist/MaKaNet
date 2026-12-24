from __future__ import annotations

import torch

from ultralytics.yolo.engine.results import Results
from ultralytics.yolo.utils import DEFAULT_CFG, ops
from ultralytics.yolo.v8.detect.predict import DetectionPredictor

__all__ = ['MaKaNetPredictor']


class MaKaNetPredictor(DetectionPredictor):
    """Predictor for multi-task (bbox + mask + keypoints)."""

    def __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks=None):
        super().__init__(cfg, overrides, _callbacks)
        self.args.task = 'makanet'

    def postprocess(self, preds, img, orig_imgs):
        """NMS, then reconstruct masks and keypoints and pack them into ``Results``."""
        nkpt, ndim = self.model.kpt_shape
        nk = nkpt * ndim

        p = ops.non_max_suppression(preds[0],
                                    self.args.conf,
                                    self.args.iou,
                                    agnostic=self.args.agnostic_nms,
                                    max_det=self.args.max_det,
                                    nc=len(self.model.names),
                                    classes=self.args.classes)

        results = []
        proto = preds[1][-2] if len(preds[1]) == 4 else preds[1]

        for i, pred in enumerate(p):
            orig_img = orig_imgs[i] if isinstance(orig_imgs, list) else orig_imgs
            path = self.batch[0]
            img_path = path[i] if isinstance(path, list) else path

            if not len(pred):
                results.append(Results(orig_img=orig_img, path=img_path, names=self.model.names,
                                       boxes=pred[:, :6]))
                continue

            # pred layout: [x1,y1,x2,y2,conf,cls, mask_coeff(nm), keypoints(nk)]
            if nk > 0:
                mask_coeff_cols = pred[:, 6:-nk] if pred.shape[1] > 6 + nk else pred[:, 6:6]
            else:
                mask_coeff_cols = pred[:, 6:]

            if self.args.retina_masks:
                if not isinstance(orig_imgs, torch.Tensor):
                    pred[:, :4] = ops.scale_boxes(img.shape[2:], pred[:, :4], orig_img.shape)
                masks = ops.process_mask_native(proto[i], mask_coeff_cols, pred[:, :4], orig_img.shape[:2])
            else:
                masks = ops.process_mask(proto[i], mask_coeff_cols, pred[:, :4], img.shape[2:], upsample=True)
                if not isinstance(orig_imgs, torch.Tensor):
                    pred[:, :4] = ops.scale_boxes(img.shape[2:], pred[:, :4], orig_img.shape)

            if nk > 0:
                pred_kpts = pred[:, -nk:].view(len(pred), nkpt, ndim)
                pred_kpts = ops.scale_coords(img.shape[2:], pred_kpts, orig_img.shape)
            else:
                pred_kpts = torch.zeros((len(pred), 0, 0), device=pred.device)

            results.append(Results(orig_img=orig_img,
                                   path=img_path,
                                   names=self.model.names,
                                   boxes=pred[:, :6],
                                   masks=masks,
                                   keypoints=pred_kpts))
        return results

