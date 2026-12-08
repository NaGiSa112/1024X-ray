"""Merge both tool candidate batches into one annotation workspace with safe names.

    python src/build_annotation_workspace.py

Why a separate workspace.  The two batches come from different image pools:

  batch 1  test2 (unlabelled competition images)      -> proposals only
  batch 2  train images with a confident tool proposal but no tool label -> GT + proposal

A labeler needs one directory it can open, and the two pools share 5-digit filenames
(`00007.jpg` exists in both).  Earlier in this project pseudo-labels overwrote 2,037 training
label files for exactly this reason, so every file here is prefixed: `t2_` for test2 and
`tr_` for train.  Collisions are impossible.

The workspace also ships `classes.txt` (labelImg reads it) and `README_先看这个.md` so the
reviewer does not need to be told anything outside this folder.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

from PIL import Image

ROOT = Path(r"E:\X光")
B1 = ROOT / "runs" / "annotation" / "tool_round1"     # test2 candidates
B2 = ROOT / "runs" / "annotation" / "tool_round2"     # train, unlabeled-tool candidates
WS = ROOT / "runs" / "annotation" / "WORKSPACE"
CLASSES = ["drinkbottle", "glassbottle", "knife", "laptop",
           "metalbottle", "pressuretank", "tool", "umbrella"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", action="store_true", help="wipe the workspace first")
    args = ap.parse_args()

    if args.clean and WS.exists():
        shutil.rmtree(WS)
    img_dir = WS / "images"
    lbl_dir = WS / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    stats = {}
    for tag, src, prefix in (("test2", B1, "t2_"), ("train", B2, "tr_")):
        n_img = n_box = 0
        if not src.is_dir():
            stats[tag] = {"images": 0, "boxes": 0}
            continue
        for p in sorted((src / "images").glob("*.jpg")):
            dst = img_dir / f"{prefix}{p.name}"
            if not dst.exists():
                try:
                    os.link(p, dst)
                except OSError:
                    dst.write_bytes(p.read_bytes())
            lab = src / "labels" / (p.stem + ".txt")
            out = lbl_dir / f"{prefix}{p.stem}.txt"
            if lab.is_file():
                text = lab.read_text(encoding="utf-8")
                out.write_text(text, encoding="utf-8")
                n_box += sum(1 for ln in text.splitlines() if ln.strip())
            n_img += 1
        stats[tag] = {"images": n_img, "boxes": n_box}

    (WS / "classes.txt").write_text("\n".join(CLASSES) + "\n", encoding="utf-8")
    (WS / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    total_img = sum(s["images"] for s in stats.values())
    readme = f"""# tool 补标工作区

## 打开方式

用任何支持 **YOLO txt** 的标注工具打开这个目录：

| 工具 | 操作 |
| --- | --- |
| **X-AnyLabeling** | 新建工程 → 图片目录选 `images/` → 格式选 YOLO → 类别文件 `classes.txt` |
| labelImg | `Open Dir` 选 `images/`，`Change Save Dir` 选 `labels/`，格式切到 YOLO |
| CVAT | 上传 images + labels 作为预标注 |

## 这批数据是什么

| 来源 | 图片数 | 预填框数 | 前缀 | 说明 |
| --- | ---: | ---: | --- | --- |
| test2（无标注测试集） | {stats['test2']['images']} | {stats['test2']['boxes']} | `t2_` | 融合模型 tool 分数 ≥0.20 的预测 |
| 训练集（漏标候选） | {stats['train']['images']} | {stats['train']['boxes']} | `tr_` | **有 GT 标注、但没有 tool 框**，而模型高置信预测了 tool |
| **合计** | **{total_img}** | | | |

## 你要做的三件事

1. **删**：预填的 tool 框里，明显不是工具的（拉链、金属条、笔、钥匙、装饰）→ 删掉该框
2. **留**：确实是工具的 → 保留，边界不准就微调
3. **补**：图里还有别的工具没被框出来 → 补上（同样标 tool）

`tr_` 开头的图里还带着**原有的其它类别标注**（瓶子、刀、电脑等），**请不要动它们**，只处理 tool 框。

## 判断标准

`tool` = 钳子 / 扳手 / 螺丝刀 / 剪刀 / 多功能工具 / 美工刀之类的手动工具
`knife` = 刀（折叠刀、直刀、匕首）

边界模糊的（美工刀、瑞士军刀、剪刀）：按**外形更像刀还是更像工具**判断。
如果觉得现有 `knife` 里也有该算 tool 的，记下图片名告诉我，那属于另一批修正。

## 如果不想开标注工具

先看 `sheet_01.png`（在 `tool_round1/` 和 `tool_round2/` 下），是候选框的缩略图。
把"明显不是工具"的图片名发给我，我批量删掉它们的框，剩下的直接用。
这样可能 20 分钟就够。

## 标完之后

告诉我，我会：
1. 合并进训练集（作为**真实标注**，不是伪标签）
2. 用 5 折配对比较验证 tool 是否提升（判定门槛 0.8 分）
3. 达标则重训一个成员，重新融合

## 预期

tool 现有 **126 个训练框**。这批如果保留 60-80 个，能涨到 **190-210 个（+50~65%）**。
单这一批可能还不够跨过 0.8 分的判定门槛，但它是唯一能持续加码的方向——标完一批可以再挖一批。
"""
    (WS / "README_先看这个.md").write_text(readme, encoding="utf-8")

    print(f"workspace: {WS}")
    for tag, s in stats.items():
        print(f"  {tag:<8} {s['images']:>4} images, {s['boxes']:>4} prefilled boxes")
    print(f"  total   {total_img:>4} images")
    print(f"-> {WS / 'README_先看这个.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
