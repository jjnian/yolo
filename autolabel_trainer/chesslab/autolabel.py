"""用当前模型给 raw/ 里的真实截图自动打框 (YOLO txt 格式),
并按"主动学习"原则挑出最该让人看的图, 放进 review/ 队列。

挑图原则:
    confidence -> 框的平均置信度越低, 越优先 (模型最没把握的)
    count      -> 检测到的框越少, 越优先 (可能漏检的)
"""
from __future__ import annotations

import shutil
from pathlib import Path

from .config import Config

_IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


def run(cfg: Config) -> None:
    from ultralytics import YOLO

    a = cfg.raw["autolabel"]
    weights = cfg.current_weights()
    print(f"使用权重: {weights}")
    model = YOLO(weights)

    images = [f for f in sorted(cfg.raw_dir.iterdir())
              if f.suffix.lower() in _IMG_EXT]
    # 已经送修或已确认过的就跳过
    done = {p.stem for p in cfg.labeled_dir.glob("*.txt")}
    done |= {p.stem for p in cfg.review_dir.glob("*.txt")}
    images = [f for f in images if f.stem not in done]
    if not images:
        print("raw/ 里没有待标注的新图。先用 capture 采集。")
        return

    print(f"对 {len(images)} 张图自动预标注 ...")
    scored: list[tuple[float, Path, list[str]]] = []
    for img in images:
        res = model.predict(str(img), conf=a["conf"], iou=a["iou"],
                            verbose=False)[0]
        lines, confs = [], []
        for b in res.boxes:
            cls = int(b.cls)
            x, y, w, h = b.xywhn[0].tolist()
            conf = float(b.conf)
            lines.append(f"{cls} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
            confs.append(conf)

        # 写到 auto/ (完整预标注备份)
        (cfg.auto_dir / f"{img.stem}.txt").write_text("\n".join(lines), encoding="utf-8")

        if a["uncertainty"] == "count":
            score = len(lines)                 # 越少越优先
        else:
            score = sum(confs) / len(confs) if confs else 0.0  # 越低越优先
        scored.append((score, img, lines))

    scored.sort(key=lambda t: t[0])            # 升序: 最不确定的在前
    batch = int(a["review_batch"])
    chosen = scored[:batch]
    for _score, img, lines in chosen:
        shutil.copy(img, cfg.review_dir / img.name)
        (cfg.review_dir / f"{img.stem}.txt").write_text("\n".join(lines), encoding="utf-8")

    print(f"已挑选 {len(chosen)} 张最该复核的图到: {cfg.review_dir}")
    print("下一步: 运行 `python main.py review` 快速修正。")
