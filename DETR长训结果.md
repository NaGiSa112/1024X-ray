# RT-DETR 长训练结果

生成时间: 2026-12-08 07:12

## 设计

| 阶段 | 累计轮数 | lr | 起点 |
| --- | ---: | ---: | --- |
| 原始 R1 | 23 | 0.0008 | rtdetr_hixray.pt（HiXray X 光预训练） |
| A | 23 + 37 = 60 | 0.0004 | R1 最佳检查点 |
| B | 60 + 60 = 120 | 0.0002 | A 的最佳检查点 |

增强参数严格复制原始运行：mosaic 0、mixup 0、erasing 0.4、scale 0.3、imgsz 640、AdamW、cos_lr。

## 结果

- **RT_detr60**: 37 轮，训练内最佳 0.70405 (ep29)

| ep | mAP50 |
| ---: | ---: |
| 30 | 0.69033 |
| 31 | 0.69005 |
| 32 | 0.69405 |
| 33 | 0.69182 |
| 34 | 0.69135 |
| 35 | 0.69168 |
| 36 | 0.68783 |
| 37 | 0.69302 |

- **RT_detr120**: 32 轮，训练内最佳 0.73251 (ep26)

| ep | mAP50 |
| ---: | ---: |
| 25 | 0.7248 |
| 26 | 0.73251 |
| 27 | 0.73116 |
| 28 | 0.72322 |
| 29 | 0.73117 |
| 30 | 0.7184 |
| 31 | 0.72104 |
| 32 | 0.72482 |

## 判定门槛

- 单模型 mAP50 需要达到 0.75 以上才考虑进融合（现有成员最弱 H1 = 0.7566）
- 进融合需要超过 0.8489（v3）；用 5 折配对比较，门槛 0.8 分
- 若 DETR 到 0.75 但融合无增益，结论即为"该架构在本数据规模下无法与 YOLOv8l 竞争"

## 日志

```
[12-08 00:19:50] waiting for GPU: busy processes 4, free 11029 MiB
[12-08 00:21:50] waiting for GPU: busy processes 2, free 16460 MiB
[12-08 00:23:51] train RT_detr60 : init=E:\X光\runs\first_test\R1_rtdetr1024\weights\best_map50.pt epochs=37 lr=0.0004 imgsz=640 batch=8
[12-08 00:23:51] RT_detr60 TRAINING FAILED (exit 2)
[12-08 00:23:51]     
[12-08 00:23:51]                          [--project PROJECT] [--epochs EPOCHS] [--imgsz IMGSZ]
[12-08 00:23:51]                          [--batch BATCH] [--lr0 LR0] [--device DEVICE]
[12-08 00:23:51]                          [--workers WORKERS] [--seed SEED]
[12-08 00:23:51]                          [--close-mosaic CLOSE_MOSAIC]
[12-08 00:23:51]                          [--warmup-epochs WARMUP_EPOCHS] [--scale SCALE]
[12-08 00:23:51]                          [--mosaic MOSAIC] [--mixup MIXUP] [--flipud FLIPUD]
[12-08 00:23:51]                          [--degrees DEGREES] [--erasing ERASING] [--cls CLS]
[12-08 00:23:51]                          [--box BOX] [--save-period SAVE_PERIOD] [--resume]
[12-08 00:23:51]                          [--map50-floor MAP50_FLOOR] [--arch {yolo,rtdetr}]
[12-08 00:23:51]                          [--dry-run]
[12-08 00:23:51]    train_map50.py: error: unrecognized arguments: --fliplr 0.5
[12-08 00:23:51] stage A produced no checkpoint; stage B skipped
[12-08 00:23:51] === RT-DETR chain finished ===
[12-08 00:23:51] report -> E:\X光\DETR长训结果.md
[12-08 00:27:30] === RT-DETR chain: stage A completes 60 epochs, stage B attempts 120 ===
[12-08 00:27:31] train RT_detr60 : init=E:\X光\runs\first_test\R1_rtdetr1024\weights\best_map50.pt epochs=37 lr=0.0004 imgsz=640 batch=8
[12-08 04:02:56] RT_detr60 training finished
[12-08 04:02:56] eval RT_detr60_640
[12-08 04:03:26]      RT_detr60_640 @640   mAP50 0.7035  drink 0.5819  tool 0.4025  knife 0.4988  glass 0.8399  ptank 0.4735
[12-08 04:03:26] stage B: 3.4 h left before 07:30, fitting 32 epochs (cap 60)
[12-08 04:03:26] train RT_detr120 : init=E:\X光\runs\first_test\RT_detr60\weights\best_map50.pt epochs=32 lr=0.0002 imgsz=640 batch=8
[12-08 07:11:32] RT_detr120 training finished
[12-08 07:11:32] eval RT_detr120_640
[12-08 07:12:00]      RT_detr120_640 @640   mAP50 0.7307  drink 0.5719  tool 0.4899  knife 0.6123  glass 0.8336  ptank 0.4867
[12-08 07:12:00] === RT-DETR chain finished ===
```
