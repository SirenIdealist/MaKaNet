"""Module entry point for MaKaNet training."""

from __future__ import annotations

import argparse

from makanet import MaKaNet


def main():
    parser = argparse.ArgumentParser(description="Train MaKaNet")
    parser.add_argument("--model", default="configs/model/makanet.yaml")
    parser.add_argument("--data", required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--project", default=None)
    parser.add_argument("--name", default=None)
    parser.add_argument("--seg-bce-weight", type=float,
                        help="BCE weight in [0, 1] (Dice weight = 1 - BCE weight, default from makanet/cfg/default.yaml)")
    parser.add_argument("--mask-kpt-constraint", type=float)
    args = parser.parse_args()
    model = MaKaNet(args.model, task="makanet")
    model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                device=args.device, workers=args.workers, project=args.project, name=args.name,
                seg_bce_weight=args.seg_bce_weight,
                mask_kpt_constraint=args.mask_kpt_constraint)


if __name__ == "__main__":
    main()
