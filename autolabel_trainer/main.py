#!/usr/bin/env python3
"""自动标注 + 主动学习训练 —— 命令行入口。

典型流程 (棋子 + 星级):
    python main.py synth        # 1. 用素材合成带标签的图 (零手工标注)
    python main.py split        # 2. 合成数据组成数据集
    python main.py train        # 3. 训练初版模型
    python main.py capture      # 4. 采集真实游戏截图
    python main.py autolabel    # 5. 模型自动预标注, 挑最不确定的送修
    python main.py review       # 6. 快速人工修正 (鼠标点几下)
    python main.py split        # 7. 把确认数据并入数据集
    python main.py train        # 8. 重训, 模型变强
    # 重复 4~8, 越往后标注越省事

    python main.py loop         # 把 4~8 串成一轮自动跑 (review 仍需你操作)
"""
from __future__ import annotations

import argparse
from pathlib import Path

from chesslab.config import load_config


def main():
    ap = argparse.ArgumentParser(description="YOLO 自动标注 + 主动学习训练")
    ap.add_argument("cmd", choices=[
        "synth", "capture", "autolabel", "review", "split", "train", "loop", "info"])
    ap.add_argument("-c", "--config", default=str(Path(__file__).parent / "config.yaml"))
    ap.add_argument("--no-synth", action="store_true",
                    help="split 时不并入合成数据 (只用人工确认的真实数据)")
    args = ap.parse_args()

    cfg = load_config(args.config)

    if args.cmd == "info":
        print(f"工作区: {cfg.workspace}")
        print(f"类别数: {len(cfg.class_names)}")
        print(f"类别: {cfg.class_names}")
        print(f"当前权重: {cfg.current_weights()}")
        return

    if args.cmd == "synth":
        from chesslab import synth
        synth.generate(cfg)
    elif args.cmd == "capture":
        from chesslab import capture
        capture.collect(cfg)
    elif args.cmd == "autolabel":
        from chesslab import autolabel
        autolabel.run(cfg)
    elif args.cmd == "review":
        from chesslab import review
        review.run(cfg)
    elif args.cmd == "split":
        from chesslab import dataset
        dataset.build(cfg, use_synth=not args.no_synth)
    elif args.cmd == "train":
        from chesslab import train
        train.run(cfg)
    elif args.cmd == "loop":
        _loop(cfg)


def _loop(cfg):
    """一轮主动学习: 采集 -> 预标注 -> (人工修正) -> 并入 -> 重训。"""
    from chesslab import autolabel, dataset, review, train
    print("=== 主动学习一轮 ===")
    print("[1/4] 自动预标注 raw/ 中的新图 ...")
    autolabel.run(cfg)
    print("[2/4] 人工快速修正 (关闭窗口后继续) ...")
    review.run(cfg)
    print("[3/4] 合并数据集 ...")
    dataset.build(cfg)
    print("[4/4] 重新训练 ...")
    train.run(cfg)
    print("=== 本轮完成, 模型已更新 ===")


if __name__ == "__main__":
    main()
