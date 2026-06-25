"""采集真实截图到 raw/ 目录, 供后续自动预标注。

支持三种来源 (config.yaml -> capture.source):
    screen  屏幕区域定时截图 (需要 pip install mss)
    video   从视频文件按帧间隔抽帧
    folder  从已有图片目录导入
"""
from __future__ import annotations

import shutil
import time
from pathlib import Path

import cv2

from .config import Config

_IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


def _next_index(raw_dir: Path) -> int:
    mx = -1
    for f in raw_dir.glob("raw_*.jpg"):
        try:
            mx = max(mx, int(f.stem.split("_")[1]))
        except (IndexError, ValueError):
            pass
    return mx + 1


def collect(cfg: Config) -> None:
    c = cfg.raw["capture"]
    src = c["source"]
    if src == "screen":
        _from_screen(cfg, c)
    elif src == "video":
        _from_video(cfg, c)
    elif src == "folder":
        _from_folder(cfg, c)
    else:
        raise ValueError(f"未知 capture.source: {src} (screen/video/folder)")


def _from_screen(cfg: Config, c: dict) -> None:
    try:
        import mss
    except ImportError as e:
        raise SystemExit("screen 模式需要 mss: pip install mss") from e
    import numpy as np

    region = c.get("region")
    idx = _next_index(cfg.raw_dir)
    count = int(c["count"])
    interval = float(c["interval"])
    print(f"屏幕采集: 每 {interval}s 一张, 共 {count} 张. Ctrl+C 可提前停止。")
    with mss.mss() as sct:
        mon = sct.monitors[1] if not region else {
            "left": region[0], "top": region[1],
            "width": region[2], "height": region[3]}
        try:
            for i in range(count):
                frame = np.array(sct.grab(mon))[:, :, :3]  # BGRA->BGR
                out = cfg.raw_dir / f"raw_{idx + i:06d}.jpg"
                cv2.imwrite(str(out), frame)
                if (i + 1) % 10 == 0:
                    print(f"  {i + 1}/{count}")
                time.sleep(interval)
        except KeyboardInterrupt:
            print("\n已停止。")
    print(f"完成. 图片在: {cfg.raw_dir}")


def _from_video(cfg: Config, c: dict) -> None:
    path = c.get("video_path", "")
    if not path or not Path(path).exists():
        raise SystemExit(f"找不到视频: {path}")
    every = int(c.get("video_every", 15))
    idx = _next_index(cfg.raw_dir)
    cap = cv2.VideoCapture(path)
    fno = saved = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if fno % every == 0:
            cv2.imwrite(str(cfg.raw_dir / f"raw_{idx + saved:06d}.jpg"), frame)
            saved += 1
        fno += 1
    cap.release()
    print(f"完成. 从视频抽取 {saved} 张到: {cfg.raw_dir}")


def _from_folder(cfg: Config, c: dict) -> None:
    folder = Path(c.get("import_folder", ""))
    if not folder.is_dir():
        raise SystemExit(f"找不到导入目录: {folder}")
    idx = _next_index(cfg.raw_dir)
    saved = 0
    for f in sorted(folder.iterdir()):
        if f.suffix.lower() in _IMG_EXT:
            shutil.copy(f, cfg.raw_dir / f"raw_{idx + saved:06d}.jpg")
            saved += 1
    print(f"完成. 导入 {saved} 张到: {cfg.raw_dir}")
