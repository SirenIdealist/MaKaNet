"""Train MaKaNet, defaulting to the checked-in reviewer demo."""

from __future__ import annotations

import argparse
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / 'configs' / 'model' / 'makanet.yaml'
DEFAULT_DATA = ROOT / 'configs' / 'dataset' / 'data_demo.yaml'


def parse_args():
    parser = argparse.ArgumentParser(description='Train MaKaNet on the demo or a custom dataset.')
    parser.add_argument('--model', default=str(DEFAULT_MODEL), help='model yaml or .pt')
    parser.add_argument('--data', default=str(DEFAULT_DATA), help='dataset yaml')
    parser.add_argument('--epochs', type=int, default=500, help='number of epochs')
    parser.add_argument('--imgsz', type=int, default=640, help='training image size')
    parser.add_argument('--batch', type=int, default=16, help='batch size')
    parser.add_argument('--lr0', type=float, default=1e-4)
    parser.add_argument('--patience', type=int, default=80)
    parser.add_argument('--seg-bce-weight', type=float,
                        help='BCE weight in [0, 1] (Dice weight = 1 - BCE weight, default from makanet/cfg/default.yaml)')
    parser.add_argument('--mask-kpt-constraint', type=float,
                        help='weight of the mask-aware keypoint consistency loss (0 disables it)')
    parser.add_argument('--device', default='0' if torch.cuda.is_available() else 'cpu',
                        help='CUDA device index, or cpu; auto-selects CUDA when available')
    parser.add_argument('--deterministic', action=argparse.BooleanOptionalAction, default=False,
                        help='use deterministic algorithms (unsupported by CUDA grid_sample backward)')
    parser.add_argument('--amp', action=argparse.BooleanOptionalAction, default=False,
                        help='enable mixed precision; disabled by default to keep the demo offline')
    parser.add_argument('--workers', type=int, default=0,
                        help='data loader workers; zero is the most portable demo setting')
    parser.add_argument('--project', default='runs')
    parser.add_argument('--name', default='demo')
    parser.add_argument('--resume', action='store_true')
    return parser.parse_args()


def main():
    args = parse_args()
    try:
        ultralytics_version = version('ultralytics')
    except PackageNotFoundError as exc:
        raise SystemExit('Ultralytics is not installed. Run: python -m pip install -e .') from exc
    if ultralytics_version != '8.0.124':
        raise SystemExit(
            f'MaKaNet requires ultralytics==8.0.124, found {ultralytics_version}. '
            'Run: python -m pip install -e .')

    from makanet import MaKaNet

    model = MaKaNet(args.model, task='makanet')
    model.train(data=args.data,
                epochs=args.epochs,
                imgsz=args.imgsz,
                batch=args.batch,
                lr0=args.lr0,
                patience=args.patience,
                device=args.device,
                deterministic=args.deterministic,
                amp=args.amp,
                workers=args.workers,
                project=args.project,
                name=args.name,
                resume=args.resume,
                seg_bce_weight=args.seg_bce_weight,
                mask_kpt_constraint=args.mask_kpt_constraint)


if __name__ == '__main__':
    main()
