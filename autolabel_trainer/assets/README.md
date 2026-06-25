# 素材放置说明

把素材按下面结构放好, 棋子名要和 config.yaml 里的 `pieces` 一致。

```
assets/
  pieces/
    akali.png        # 棋子图标, 透明底(RGBA) PNG
    garen.png
    ...
  stars/
    star.png         # 单颗星图标, 透明底 (可选; 没有就用代码画的金星)
  backgrounds/
    board1.jpg       # 棋盘背景图 (可选; 没有就用随机底色)
    board2.jpg
```

- 棋子素材建议: 抠好背景的单位头像/立绘, 越接近游戏里实际显示越好。
- 背景素材建议: 直接用几张游戏对局截图(不带棋子的空棋盘) 效果最好。
