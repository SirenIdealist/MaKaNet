"""MaKaNet prediction entry point."""

from __future__ import annotations

import argparse

from makanet import MaKaNet


def parse_args():
    parser = argparse.ArgumentParser(description='Run MaKaNet segment_pose inference.')
    parser.add_argument('--weights', required=True, help='model .pt or .yaml')
    parser.add_argument('--source', required=True, help='image / dir / video / glob')
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--conf', type=float, default=0.25)
    parser.add_argument('--iou', type=float, default=0.45)
    parser.add_argument('--device', default='')
    parser.add_argument('--save', action='store_true', help='save annotated images')
    parser.add_argument('--project', default=None)
    parser.add_argument('--name', default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    model = MaKaNet(args.weights, task='makanet')
    model.predict(source=args.source,
                  imgsz=args.imgsz,
                  conf=args.conf,
                  iou=args.iou,
                  device=args.device,
                  save=args.save,
                  project=args.project,
                  name=args.name)


if __name__ == '__main__':
    main()
