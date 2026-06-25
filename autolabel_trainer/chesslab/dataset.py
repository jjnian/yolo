"""把 合成数据(synth/) + 人工确认数据(labeled/) 合并成 YOLO 数据集,
并生成 data.yaml。"""
from __future__ import annotations

import random
import shutil
from pathlib import Path

import yaml

from .config import Config

_IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


def _clear(d: Path):
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True, exist_ok=True)


def build(cfg: Config, val_ratio: float = 0.15, use_synth: bool = True) -> Path:
    ds = cfg.dataset_dir
    for split in ("train", "val"):
        _clear(ds / "images" / split)
        _clear(ds / "labels" / split)

    n_train = n_val = 0

    # 1) 合成数据 (已自带 train/val 划分)
    if use_synth and (cfg.synth_dir / "images").exists():
        for split in ("train", "val"):
            simg = cfg.synth_dir / "images" / split
            if not simg.is_dir():
                continue
            for img in simg.iterdir():
                if img.suffix.lower() not in _IMG_EXT:
                    continue
                lbl = cfg.synth_dir / "labels" / split / f"{img.stem}.txt"
                if not lbl.exists():
                    continue
                shutil.copy(img, ds / "images" / split / img.name)
                shutil.copy(lbl, ds / "labels" / split / f"{img.stem}.txt")
                if split == "train":
                    n_train += 1
                else:
                    n_val += 1

    # 2) 人工确认数据 (随机划分 val)
    labeled = [f for f in cfg.labeled_dir.iterdir()
               if f.suffix.lower() in _IMG_EXT
               and (cfg.labeled_dir / f"{f.stem}.txt").exists()]
    random.shuffle(labeled)
    for k, img in enumerate(labeled):
        split = "val" if k < len(labeled) * val_ratio else "train"
        shutil.copy(img, ds / "images" / split / img.name)
        shutil.copy(cfg.labeled_dir / f"{img.stem}.txt",
                    ds / "labels" / split / f"{img.stem}.txt")
        if split == "train":
            n_train += 1
        else:
            n_val += 1

    data = {
        "path": str(ds.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {i: n for i, n in enumerate(cfg.class_names)},
    }
    with open(cfg.data_yaml, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)

    print(f"数据集已生成: train={n_train}  val={n_val}  类别数={len(cfg.class_names)}")
    print(f"data.yaml -> {cfg.data_yaml}")
    if n_train == 0:
        print("⚠ 训练集为空: 先 synth 合成 或 review 确认一些图。")
    return cfg.data_yaml
