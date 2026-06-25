"""轻量级框修正 GUI (基于 OpenCV)。

快捷键:
    鼠标左键拖动   画新框 (用当前类别)
    鼠标右键单击   选中框 (落在框内)
    d / Delete     删除选中的框
    [ / ]          当前类别 -1 / +1  (同时改选中框的类别)
    0-9            把当前类别设为该数字 (按住 shift+数字 = +10)
    f              过滤: 只显示当前类别名输入 (跳过)
    u              撤销上一步
    s / 空格        保存并下一张
    p              上一张 (不保存当前修改)
    x              丢弃这张 (从队列删除, 不进训练集)
    q / Esc        退出
确认后的标签写入 labeled/ , 同时从 review/ 队列移除。
"""
from __future__ import annotations

import copy
from pathlib import Path

import cv2

from .config import Config

_IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
_WIN = "review (s=save  d=del  [ ]=class  q=quit)"


def _palette(n: int):
    import colorsys
    cols = []
    for i in range(max(1, n)):
        r, g, b = colorsys.hsv_to_rgb(i / max(1, n), 0.8, 1.0)
        cols.append((int(b * 255), int(g * 255), int(r * 255)))
    return cols


class _Editor:
    def __init__(self, names: list[str]):
        self.names = names
        self.colors = _palette(len(names))
        self.cur_cls = 0
        self.reset_image()

    def reset_image(self):
        self.boxes: list[list] = []   # 每个: [cls, x0, y0, x1, y1] 像素坐标
        self.selected = -1
        self.drawing = False
        self.start = None
        self.cursor = None
        self.history: list = []

    def push(self):
        self.history.append(copy.deepcopy(self.boxes))
        if len(self.history) > 50:
            self.history.pop(0)

    def undo(self):
        if self.history:
            self.boxes = self.history.pop()
            self.selected = -1

    def on_mouse(self, event, x, y, flags, _):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.start = (x, y)
            self.cursor = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.drawing:
            self.cursor = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.drawing:
            self.drawing = False
            x0, y0 = self.start
            x1, y1 = x, y
            if abs(x1 - x0) > 4 and abs(y1 - y0) > 4:
                self.push()
                self.boxes.append([self.cur_cls,
                                   min(x0, x1), min(y0, y1),
                                   max(x0, x1), max(y0, y1)])
                self.selected = len(self.boxes) - 1
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.selected = self._hit(x, y)
            if self.selected >= 0:
                self.cur_cls = self.boxes[self.selected][0]

    def _hit(self, x, y) -> int:
        best, best_area = -1, None
        for i, (_, x0, y0, x1, y1) in enumerate(self.boxes):
            if x0 <= x <= x1 and y0 <= y <= y1:
                area = (x1 - x0) * (y1 - y0)
                if best_area is None or area < best_area:  # 选最小的(更可能是想点的)
                    best, best_area = i, area
        return best

    def render(self, img):
        canvas = img.copy()
        for i, (cls, x0, y0, x1, y1) in enumerate(self.boxes):
            col = self.colors[cls % len(self.colors)]
            thick = 3 if i == self.selected else 1
            cv2.rectangle(canvas, (x0, y0), (x1, y1), col, thick)
            label = self.names[cls] if cls < len(self.names) else str(cls)
            cv2.putText(canvas, label, (x0, max(12, y0 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
        if self.drawing and self.start and self.cursor:
            cv2.rectangle(canvas, self.start, self.cursor, (0, 255, 0), 1)
        hud = f"[{self.cur_cls}] {self.names[self.cur_cls]}   boxes={len(self.boxes)}"
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 22), (0, 0, 0), -1)
        cv2.putText(canvas, hud, (6, 16), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 255, 255), 1, cv2.LINE_AA)
        return canvas


def _read_labels(txt: Path, w: int, h: int) -> list[list]:
    boxes = []
    if txt.exists():
        for line in txt.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            cls, cx, cy, bw, bh = parts
            cls = int(float(cls))
            cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
            boxes.append([cls, int(cx - bw / 2), int(cy - bh / 2),
                          int(cx + bw / 2), int(cy + bh / 2)])
    return boxes


def _write_labels(txt: Path, boxes: list[list], w: int, h: int) -> None:
    lines = []
    for cls, x0, y0, x1, y1 in boxes:
        cx = (x0 + x1) / 2 / w
        cy = (y0 + y1) / 2 / h
        bw = abs(x1 - x0) / w
        bh = abs(y1 - y0) / h
        lines.append(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    txt.write_text("\n".join(lines), encoding="utf-8")


def run(cfg: Config) -> None:
    names = cfg.class_names
    imgs = [f for f in sorted(cfg.review_dir.iterdir())
            if f.suffix.lower() in _IMG_EXT]
    if not imgs:
        print("review/ 队列为空。先运行 autolabel 生成待复核的图。")
        return

    ed = _Editor(names)
    cv2.namedWindow(_WIN, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(_WIN, ed.on_mouse)

    i = 0
    print(f"共 {len(imgs)} 张待复核。s=保存下一张, q=退出。")
    while 0 <= i < len(imgs):
        path = imgs[i]
        img = cv2.imread(str(path))
        if img is None:
            i += 1
            continue
        h, w = img.shape[:2]
        ed.reset_image()
        ed.boxes = _read_labels(path.with_suffix(".txt"), w, h)

        while True:
            cv2.imshow(_WIN, ed.render(img))
            k = cv2.waitKey(20) & 0xFF
            if k == 255:
                continue
            if k in (ord('q'), 27):
                cv2.destroyAllWindows()
                print(f"退出。已处理到第 {i + 1}/{len(imgs)} 张。")
                return
            elif k in (ord('s'), ord(' ')):
                _commit(cfg, path, img, ed.boxes, w, h)
                i += 1
                break
            elif k == ord('p'):
                i = max(0, i - 1)
                break
            elif k == ord('x'):              # 丢弃这张
                path.unlink(missing_ok=True)
                path.with_suffix(".txt").unlink(missing_ok=True)
                i += 1
                break
            elif k in (ord('d'), 8):         # delete
                if ed.selected >= 0:
                    ed.push()
                    ed.boxes.pop(ed.selected)
                    ed.selected = -1
            elif k == ord('u'):
                ed.undo()
            elif k == ord('['):
                ed.cur_cls = (ed.cur_cls - 1) % len(names)
                if ed.selected >= 0:
                    ed.boxes[ed.selected][0] = ed.cur_cls
            elif k == ord(']'):
                ed.cur_cls = (ed.cur_cls + 1) % len(names)
                if ed.selected >= 0:
                    ed.boxes[ed.selected][0] = ed.cur_cls
            elif ord('0') <= k <= ord('9'):
                d = k - ord('0')
                if d < len(names):
                    ed.cur_cls = d
                    if ed.selected >= 0:
                        ed.boxes[ed.selected][0] = d

    cv2.destroyAllWindows()
    print("队列复核完成。下一步: split + train。")


def _commit(cfg: Config, path: Path, img, boxes, w, h) -> None:
    import cv2 as _cv2
    out_img = cfg.labeled_dir / path.name
    _cv2.imwrite(str(out_img), img)
    _write_labels(cfg.labeled_dir / f"{path.stem}.txt", boxes, w, h)
    # 从队列移除
    path.unlink(missing_ok=True)
    path.with_suffix(".txt").unlink(missing_ok=True)
