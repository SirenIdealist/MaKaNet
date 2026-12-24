"""Validate all image/label pairs described by a MaKaNet dataset YAML."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ultralytics.yolo.cfg import get_cfg
from ultralytics.yolo.data.utils import check_det_dataset
from ultralytics.yolo.utils import DEFAULT_CFG_DICT

from makanet.data.dataset import MaKaNetDataset


def check_dataset(data_yaml: str | Path) -> dict:
    data = check_det_dataset(str(data_yaml), autodownload=False)
    hyp = get_cfg(DEFAULT_CFG_DICT)
    hyp.task = "makanet"
    report = {"yaml": str(Path(data_yaml).resolve()), "splits": {}}
    for split in ("train", "val"):
        dataset = MaKaNetDataset(
            img_path=data[split], imgsz=640, batch_size=1, augment=False, hyp=hyp,
            rect=False, cache=False, single_cls=False, stride=32, pad=0.5,
            prefix=f"{split}: ", use_segments_keypoints=True, data=data,
        )
        report["splits"][split] = {
            "images": len(dataset),
            "instances": sum(len(label["cls"]) for label in dataset.labels),
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="dataset YAML")
    args = parser.parse_args()
    print(json.dumps(check_dataset(args.data), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
