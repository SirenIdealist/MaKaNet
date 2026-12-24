"""MaKaNet validation entry point.

"""

from __future__ import annotations

import argparse

from makanet import MaKaNet


def parse_args():
    parser = argparse.ArgumentParser(description='Validate a MaKaNet segment_pose model.')
    parser.add_argument('--weights', required=True, help='model .pt or .yaml')
    parser.add_argument('--data', required=True, help='dataset yaml')
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--conf', type=float, default=0.001)
    parser.add_argument('--iou', type=float, default=0.7)
    parser.add_argument('--device', default='')
    parser.add_argument('--plots', action='store_true')
    return parser.parse_args()


def main():
    args = parse_args()
    model = MaKaNet(args.weights, task='makanet')
    model.val(data=args.data,
              imgsz=args.imgsz,
              batch=args.batch,
              conf=args.conf,
              iou=args.iou,
              device=args.device,
              plots=args.plots)


if __name__ == '__main__':
    main()
