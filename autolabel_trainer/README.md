# 自动标注 + 主动学习训练 (棋子 + 星级识别)

解决"YOLO 大量数据手工标注太麻烦"的问题。思路:

> **素材合成冷启动(零手工标注) → 训练初版模型 → 真实截图自动预标注(按不确定度排序) → 你只快速修正 → 重训 → 循环**

第一版模型完全不用手工画框(用素材自动合成);之后每一轮模型都帮你把框打好,你只需点几下改错的地方,**越往后越快**。

---

## 1. 安装

```bash
cd autolabel_trainer
# 先按你的 CUDA 装好 PyTorch: https://pytorch.org/get-started/locally/
pip install -r requirements.txt
```

## 2. 配置

编辑 `config.yaml`:
- `pieces`: 你的所有棋子名
- `star_levels`: 星级数 (一般 3)
- `label_mode`: `combined`(每个 棋子×星级 是一个类, 推荐) 或 `piece`(只认棋子)

类别会自动展开成 `棋子名_N star`,例如 `akali_1star / akali_2star / akali_3star`。
看一眼生成的类别:

```bash
python main.py info
```

## 3. 放素材

按 `assets/README.md` 把棋子图标放进 `assets/pieces/<棋子名>.png`(透明底)。
星图标、棋盘背景图可选(没有就用代码默认值)。

## 4. 一条龙流程

```bash
python main.py synth       # 1. 用素材合成带标签训练图 (零手工标注)
python main.py split       # 2. 组装数据集 (生成 data.yaml)
python main.py train       # 3. 训练初版模型 -> workspace/models/latest.pt

python main.py capture     # 4. 采集真实游戏截图到 workspace/raw/
python main.py autolabel   # 5. 模型自动预标注, 挑最不确定的送 review/
python main.py review      # 6. 快速修正 (见下方快捷键)
python main.py split       # 7. 把确认数据并入数据集
python main.py train       # 8. 重训, 模型更强

# 重复 4~8。也可以一条命令跑一轮(review 仍需你操作):
python main.py loop
```

## 5. review 修正快捷键

| 操作 | 键 |
|---|---|
| 画新框 | 鼠标左键拖动 |
| 选中框 | 鼠标右键单击框内 |
| 删除选中框 | `d` / Delete |
| 切换当前类别 | `[` / `]` (同时改选中框) |
| 快速设类别 | 数字 `0`~`9` |
| 撤销 | `u` |
| 保存并下一张 | `s` / 空格 |
| 上一张 | `p` |
| 丢弃这张 | `x` |
| 退出 | `q` / Esc |

确认后的标签写入 `workspace/labeled/`。

## 目录结构

```
autolabel_trainer/
├── config.yaml          # 所有配置
├── main.py              # 命令行入口
├── assets/              # 你的素材 (棋子/星/背景)
├── chesslab/            # 代码
│   ├── synth.py         # 素材合成 (冷启动)
│   ├── capture.py       # 采集真实截图 (屏幕/视频/文件夹)
│   ├── autolabel.py     # 自动预标注 + 主动学习挑图
│   ├── review.py        # 快速修正 GUI
│   ├── dataset.py       # 组装 YOLO 数据集
│   └── train.py         # 训练 YOLO26
└── workspace/           # 自动生成: raw/ auto/ review/ labeled/ synth/ dataset/ models/ runs/
```

## 关于模型

- 默认基于预训练 `yolo26n.pt` 迁移学习,类别数自动取自 `data.yaml`,无需手改模型结构。
- 想换大小: 改 `config.yaml -> train.base_model`(`yolo26n/s/m/l/x.pt`)。
- 想自定义网络: 把 `train.model_cfg` 指向一个 yolo26 yaml(可复制
  `../ultralytics/cfg/models/26/yolo26.yaml` 改)。

## 关于"星级"识别的两种做法

1. **combined(默认)**: 每个 `棋子×星级` 当成一个类。最简单,纯检测就能同时输出棋子和星级,
   适合素材合成(星画在棋子上方,框包含星星作为判别特征)。
2. **piece**: 只检测棋子身份。若想分星级,可后续再加一个独立的星级判定(数星星/小分类器)。

数据量小、星级特征明显时,`combined` 通常效果最好,建议先用它。
```
