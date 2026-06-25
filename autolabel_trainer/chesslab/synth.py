"""从素材合成带标签的训练图 —— 冷启动, 几乎零手工标注。

素材目录结构:
    assets/pieces/<棋子名>.png     每个棋子的透明底(RGBA) 图标
    assets/stars/star.png          单颗星图标 (透明底, 可选)
    assets/backgrounds/*.{png,jpg} 棋盘背景图 (可选)

原理: 把棋子图标(+上方的星) 随机贴到背景上, 位置是程序决定的,
所以 bbox 标签可以直接算出来, 不需要人工画框。
"""
from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np

from .config import Config

_IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


def _load_rgba(path: Path) -> np.ndarray | None:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    elif img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    return img


def _alpha_paste(bg: np.ndarray, fg: np.ndarray, x: int, y: int) -> None:
    """把 RGBA 的 fg 按 alpha 贴到 BGR 的 bg 上, 左上角 (x, y)。原地修改 bg。"""
    h, w = fg.shape[:2]
    H, W = bg.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + w), min(H, y + h)
    if x0 >= x1 or y0 >= y1:
        return
    fx0, fy0 = x0 - x, y0 - y
    roi = bg[y0:y1, x0:x1]
    crop = fg[fy0:fy0 + (y1 - y0), fx0:fx0 + (x1 - x0)]
    alpha = crop[:, :, 3:4].astype(np.float32) / 255.0
    roi[:] = (crop[:, :, :3].astype(np.float32) * alpha +
              roi.astype(np.float32) * (1 - alpha)).astype(np.uint8)


def _resize_keep(img: np.ndarray, target_w: int) -> np.ndarray:
    h, w = img.shape[:2]
    scale = target_w / w
    return cv2.resize(img, (target_w, max(1, int(h * scale))),
                      interpolation=cv2.INTER_AREA)


def _augment(img: np.ndarray) -> np.ndarray:
    """轻度增强: 亮度抖动 + 水平翻转。保持 RGBA。"""
    out = img.copy()
    if random.random() < 0.5:
        out = cv2.flip(out, 1)
    factor = random.uniform(0.8, 1.2)
    out[:, :, :3] = np.clip(out[:, :, :3].astype(np.float32) * factor, 0, 255).astype(np.uint8)
    return out


def _iou_free(box, placed, max_overlap=0.05) -> bool:
    bx0, by0, bx1, by1 = box
    for px0, py0, px1, py1 in placed:
        ix0, iy0 = max(bx0, px0), max(by0, py0)
        ix1, iy1 = min(bx1, px1), min(by1, py1)
        iw, ih = max(0, ix1 - ix0), max(0, iy1 - iy0)
        inter = iw * ih
        area = (bx1 - bx0) * (by1 - by0)
        if area > 0 and inter / area > max_overlap:
            return False
    return True


def _make_background(size: int, backgrounds: list[np.ndarray]) -> np.ndarray:
    if backgrounds:
        bg = random.choice(backgrounds)
        bg = cv2.resize(bg, (size, size))
        return bg.copy()
    # 没有背景素材: 随机渐变/纯色, 加一点噪声
    c1 = np.random.randint(20, 90, 3)
    c2 = np.random.randint(20, 90, 3)
    grad = np.linspace(0, 1, size)[:, None, None]
    bg = (c1 * (1 - grad) + c2 * grad).astype(np.uint8)
    bg = np.repeat(bg, size, axis=1)
    noise = np.random.randint(-8, 8, bg.shape, dtype=np.int16)
    return np.clip(bg.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def generate(cfg: Config) -> None:
    s = cfg.raw["synth"]
    mode = cfg.raw["label_mode"]
    star_levels = int(cfg.raw["star_levels"])
    pieces = list(cfg.raw["pieces"])
    names = cfg.class_names
    name_to_idx = {n: i for i, n in enumerate(names)}

    assets = cfg.assets_dir
    pieces_dir = assets / "pieces"
    if not pieces_dir.is_dir():
        raise FileNotFoundError(
            f"找不到棋子素材目录: {pieces_dir}\n"
            f"请放入 <棋子名>.png (透明底). 棋子名需与 config.yaml 的 pieces 对应。"
        )

    # 载入棋子素材
    piece_imgs: dict[str, np.ndarray] = {}
    for p in pieces:
        found = None
        for ext in _IMG_EXT:
            cand = pieces_dir / f"{p}{ext}"
            if cand.exists():
                found = _load_rgba(cand)
                break
        if found is None:
            raise FileNotFoundError(f"缺少棋子素材: {pieces_dir}/{p}.png")
        piece_imgs[p] = found

    # 星星素材 (可选)
    star_img = None
    if s.get("draw_stars", True):
        for ext in _IMG_EXT:
            cand = assets / "stars" / f"star{ext}"
            if cand.exists():
                star_img = _load_rgba(cand)
                break
        if star_img is None:
            star_img = _default_star()

    # 背景素材 (可选)
    backgrounds = []
    bg_dir = assets / "backgrounds"
    if bg_dir.is_dir():
        for f in bg_dir.iterdir():
            if f.suffix.lower() in _IMG_EXT:
                img = cv2.imread(str(f))
                if img is not None:
                    backgrounds.append(img)

    size = int(s["img_size"])
    scale_lo, scale_hi = s["unit_scale"]
    val_ratio = float(s.get("val_ratio", 0.15))
    include_stars = bool(s.get("include_stars_in_box", True))

    out_root = cfg.synth_dir
    for split in ("train", "val"):
        (out_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    n_total = int(s["num_images"])
    print(f"开始合成 {n_total} 张 (类别数={len(names)}, 模式={mode}) ...")
    for i in range(n_total):
        split = "val" if random.random() < val_ratio else "train"
        canvas = _make_background(size, backgrounds)
        n_units = random.randint(int(s["min_units"]), int(s["max_units"]))
        placed_boxes: list[tuple] = []
        label_lines: list[str] = []

        for _ in range(n_units * 4):  # 多试几次找不重叠位置
            if len([l for l in label_lines]) >= n_units:
                break
            piece = random.choice(pieces)
            star = random.randint(1, star_levels)
            unit = _augment(piece_imgs[piece])
            target_w = int(size * random.uniform(scale_lo, scale_hi))
            unit = _resize_keep(unit, target_w)
            uh, uw = unit.shape[:2]

            star_h = 0
            star_row = None
            if star_img is not None and mode != "piece":
                sw = max(8, int(uw / max(3, star_levels) * 0.9))
                one = _resize_keep(star_img, sw)
                gap = max(1, sw // 6)
                row_w = star * sw + (star - 1) * gap
                star_row = np.zeros((one.shape[0], row_w, 4), dtype=np.uint8)
                sx = 0
                for _k in range(star):
                    _alpha_paste_rgba(star_row, one, sx, 0)
                    sx += sw + gap
                star_h = one.shape[0] + max(2, sw // 5)

            total_h = uh + star_h
            x = random.randint(0, max(0, size - uw))
            y = random.randint(star_h, max(star_h, size - uh))
            box = (x, y - star_h if include_stars else y, x + max(uw, (star_row.shape[1] if star_row is not None else 0)), y + uh)
            box = (max(0, box[0]), max(0, box[1]), min(size, box[2]), min(size, box[3]))
            if not _iou_free(box, placed_boxes):
                continue

            _alpha_paste(canvas, unit, x, y)
            if star_row is not None:
                star_x = x + (uw - star_row.shape[1]) // 2
                _alpha_paste(canvas, star_row, star_x, y - star_h)

            placed_boxes.append(box)
            cls_name = piece if mode == "piece" else f"{piece}_{star}star"
            cls = name_to_idx[cls_name]
            bx0, by0, bx1, by1 = box
            cx = (bx0 + bx1) / 2 / size
            cy = (by0 + by1) / 2 / size
            bw = (bx1 - bx0) / size
            bh = (by1 - by0) / size
            label_lines.append(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

        stem = f"synth_{i:06d}"
        cv2.imwrite(str(out_root / "images" / split / f"{stem}.jpg"), canvas)
        (out_root / "labels" / split / f"{stem}.txt").write_text(
            "\n".join(label_lines), encoding="utf-8")
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{n_total}")

    print(f"完成. 合成数据在: {out_root}")


def _alpha_paste_rgba(bg: np.ndarray, fg: np.ndarray, x: int, y: int) -> None:
    """RGBA 贴到 RGBA (用于拼星条)。"""
    h, w = fg.shape[:2]
    H, W = bg.shape[:2]
    x1, y1 = min(W, x + w), min(H, y + h)
    if x >= x1 or y >= y1:
        return
    crop = fg[:y1 - y, :x1 - x]
    a = crop[:, :, 3:4].astype(np.float32) / 255.0
    roi = bg[y:y1, x:x1]
    roi[:, :, :3] = (crop[:, :, :3] * a + roi[:, :, :3] * (1 - a)).astype(np.uint8)
    roi[:, :, 3:4] = np.maximum(roi[:, :, 3:4], crop[:, :, 3:4])


def _default_star(size: int = 48) -> np.ndarray:
    """没有星素材时, 用代码画一颗金色五角星。"""
    img = np.zeros((size, size, 4), dtype=np.uint8)
    cx = cy = size / 2
    r_out, r_in = size * 0.45, size * 0.18
    pts = []
    for k in range(10):
        ang = -np.pi / 2 + k * np.pi / 5
        r = r_out if k % 2 == 0 else r_in
        pts.append([cx + r * np.cos(ang), cy + r * np.sin(ang)])
    pts = np.array(pts, dtype=np.int32)
    cv2.fillPoly(img, [pts], (60, 215, 255, 255))   # BGRA 金色
    cv2.polylines(img, [pts], True, (40, 150, 200, 255), 1)
    return img
