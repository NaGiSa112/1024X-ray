# YOLOv8x 大骨干实验结果

生成时间: 2026-12-08 11:36

## 配置

| 项 | 值 |
| --- | --- |
| 骨干 | YOLOv8x（68.2M 参数，258 GFLOPs） |
| 初始化 | **COCO**（无 X 光领域预训练） |
| 轮数 | 30 |
| 数据 | yolo_x_semi：5023 原始 + 2277 test2 伪标签 + 人工纠错 |
| 输入 / batch | 1024 / 4 |

## 结果

- **@1024 + TTA**: mAP50 **0.7333**
- **@1280 + TTA**: mAP50 **0.7458**

## 参照

| 模型 | 初始化 | mAP50 |
| --- | --- | ---: |
| B | EDS-1 X光 | 0.7838 |
| F | EDS-1 X光 | 0.7858 |
| S3 | EDS-1 X光 | 0.8160 |
| SOUP | EDS-1 X光 | 0.8187 |
| YOLO11x(COCO) | COCO | 0.7010 |
| fused_best | — | 0.8590 |

## 融合测试

- 用 XV8X 替换 G：**skipped (single 0.7458 below the 0.75 member bar)**（当前最好 0.8590）

## 必须说明的混淆

本次实验把**骨干规模**和**是否用 X 光领域预训练**混在了一起：

- 现有成员全部从 EDS-1（X 光）初始化，本次从 COCO 初始化
- 项目已有的反向证据：YOLO11x 从 COCO 初始化只有 0.7010，而 YOLOv8l 从 EDS 初始化有 0.7838
- 所以即使 v8x 低于 v8l，**也不能推出"大骨干没用"**，只能说"COCO 初始化的大骨干比 EDS 初始化的小骨干差"

## 日志

```
[12-08 10:57:16] waiting: 24/30 epochs
[12-08 10:59:16] waiting: 24/30 epochs
[12-08 11:01:16] waiting: 25/30 epochs
[12-08 11:03:16] waiting: 25/30 epochs
[12-08 11:05:16] waiting: 25/30 epochs
[12-08 11:07:16] waiting: 25/30 epochs
[12-08 11:09:16] waiting: 26/30 epochs
[12-08 11:11:16] waiting: 26/30 epochs
[12-08 11:13:16] waiting: 26/30 epochs
[12-08 11:15:16] waiting: 27/30 epochs
[12-08 11:17:16] waiting: 27/30 epochs
[12-08 11:19:16] waiting: 28/30 epochs
[12-08 11:21:16] waiting: 28/30 epochs
[12-08 11:23:16] waiting: 28/30 epochs
[12-08 11:25:16] waiting: 29/30 epochs
[12-08 11:27:16] waiting: 29/30 epochs
[12-08 11:29:16] waiting: 29/30 epochs
[12-08 11:31:16] waiting: 29/30 epochs
[12-08 11:33:36] training finished with 30 epochs
[12-08 11:33:36] evaluating 1024
[12-08 11:34:35]   1024: mAP50 0.7333  {'drink': '0.5773', 'tool': '0.4242', 'knife': '0.6279', 'glass': '0.8815', 'ptank': '0.4928'}
[12-08 11:34:35] evaluating 1280
[12-08 11:36:25]   1280: mAP50 0.7458  {'drink': '0.5745', 'tool': '0.4637', 'knife': '0.6462', 'glass': '0.8775', 'ptank': '0.5381'}
[12-08 11:36:25] best single: 1280 -> 0.7458
[12-08 11:36:25]   skipped (single 0.7458 below the 0.75 member bar)
```
