"""训练 YOLO26, 训完把 best.pt 复制为 models/latest.pt 供下一轮自动预标注使用。"""
from __future__ import annotations

import shutil
from pathlib import Path

from .config import Config


def run(cfg: Config) -> None:
    from ultralytics import YOLO

    if not cfg.data_yaml.exists():
        raise SystemExit("缺少 data.yaml, 先运行 `python main.py split` 生成数据集。")

    t = cfg.raw["train"]
    # 模型来源: 自定义 cfg -> 否则用最近权重(增量) 或预训练
    if t.get("model_cfg"):
        model = YOLO(t["model_cfg"])
    else:
        model = YOLO(cfg.current_weights())

    print(f"开始训练: imgsz={t['imgsz']} epochs={t['epochs']} batch={t['batch']} device={t['device']}")
    results = model.train(
        data=str(cfg.data_yaml),
        epochs=int(t["epochs"]),
        imgsz=int(t["imgsz"]),
        batch=int(t["batch"]),
        device=t["device"],
        patience=int(t["patience"]),
        project=str(cfg.runs_dir),
        name=t["name"],
        exist_ok=False,
    )

    # 找到 best.pt 并固化为 latest.pt
    best = Path(results.save_dir) / "weights" / "best.pt"
    if best.exists():
        latest = cfg.models_dir / "latest.pt"
        shutil.copy(best, latest)
        # 也按轮次留档
        n = len(list(cfg.models_dir.glob("round_*.pt")))
        shutil.copy(best, cfg.models_dir / f"round_{n:02d}.pt")
        print(f"已更新主动学习权重: {latest}")
        print("下一轮: capture -> autolabel -> review -> split -> train")
    else:
        print(f"⚠ 没找到 best.pt: {best}")
