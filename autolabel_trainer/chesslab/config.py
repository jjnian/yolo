"""配置加载与目录管理。"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class Config:
    raw: dict
    base_dir: Path          # config.yaml 所在目录
    workspace: Path         # 数据根目录

    # 运行时计算
    class_names: list = field(default_factory=list)

    # --- 标准子目录 ---
    @property
    def assets_dir(self) -> Path:
        return self._resolve(self.raw["synth"]["assets_dir"])

    @property
    def raw_dir(self) -> Path:          # 待标注的原始截图
        return self.workspace / "raw"

    @property
    def auto_dir(self) -> Path:         # 模型预标注结果 (图+txt)
        return self.workspace / "auto"

    @property
    def review_dir(self) -> Path:       # 送人工修正的队列
        return self.workspace / "review"

    @property
    def labeled_dir(self) -> Path:      # 已确认的标签 (图+txt)
        return self.workspace / "labeled"

    @property
    def synth_dir(self) -> Path:        # 合成数据
        return self.workspace / "synth"

    @property
    def dataset_dir(self) -> Path:      # 训练用的 YOLO 数据集
        return self.workspace / "dataset"

    @property
    def runs_dir(self) -> Path:
        return self.workspace / "runs"

    @property
    def models_dir(self) -> Path:       # 保存每一轮的 best.pt
        return self.workspace / "models"

    @property
    def data_yaml(self) -> Path:
        return self.dataset_dir / "data.yaml"

    def _resolve(self, p: str | Path) -> Path:
        p = Path(p)
        return p if p.is_absolute() else (self.base_dir / p)

    def ensure_dirs(self) -> None:
        for d in (self.raw_dir, self.auto_dir, self.review_dir,
                  self.labeled_dir, self.synth_dir, self.dataset_dir,
                  self.runs_dir, self.models_dir):
            d.mkdir(parents=True, exist_ok=True)

    # 当前应使用的权重: 优先用最近训练出的, 否则用预训练 base_model
    def current_weights(self) -> str:
        latest = self.models_dir / "latest.pt"
        if latest.exists():
            return str(latest)
        return self.raw["train"]["base_model"]


def build_class_names(pieces: list[str], star_levels: int, mode: str) -> list[str]:
    if mode == "piece":
        return list(pieces)
    if mode == "combined":
        return [f"{p}_{s}star" for p in pieces for s in range(1, star_levels + 1)]
    raise ValueError(f"未知 label_mode: {mode} (应为 combined 或 piece)")


def load_config(path: str | Path = "config.yaml") -> Config:
    path = Path(path).resolve()
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    base_dir = path.parent
    ws = Path(raw["workspace"])
    workspace = ws if ws.is_absolute() else (base_dir / ws)

    cfg = Config(raw=raw, base_dir=base_dir, workspace=workspace)
    cfg.class_names = build_class_names(
        raw["pieces"], int(raw["star_levels"]), raw["label_mode"]
    )
    cfg.ensure_dirs()
    return cfg
