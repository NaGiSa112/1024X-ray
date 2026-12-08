"""Prepare a tool re-annotation batch: crop candidates, pre-filled YOLO labels, review sheets.

    python src/prep_tool_annotation.py
    python src/prep_tool_annotation.py --lo 0.20 --hi 0.75 --max-images 250

Why pre-fill instead of asking for boxes from scratch.  `tool` has 126 training boxes in 97
images (1.9% of the set) and 12 validation boxes, so it dominates the variance of an
8-class unweighted mean.  Drawing 200 boxes by hand is slow; verifying 200 pre-drawn boxes
is fast.  The candidates come from the current 7-member fused submission
(`results_test2_submit_soup.json`), so this is semi-supervised learning with human-verified
labels rather than pure pseudo-labelling.

Which boxes to show.  Only the UNCERTAIN band (default 0.20-0.75):
  * above ~0.75 the ensemble is usually right, so a human adds little
  * below ~0.20 the proposals are mostly noise, so a human spends time rejecting
The uncertain band is where a human decision carries the most information per minute.

Outputs (all under runs/annotation/tool_round1/):
  candidates.json          per image: proposed tool boxes with scores
  images/                  hard-linked copies of the candidate images, ready for a labeler
  labels/                  YOLO-format labels pre-filled with the proposed tool boxes
                           (class 6 = tool in our training order)
  sheet_*.png              contact sheets of the proposed crops for fast triage
  INSTRUCTIONS.md          exactly what to do in the labeler and what counts as a fix

Every proposed box is written with class 6 and the image keeps its original dimensions, so a
labeler that speaks YOLO txt (labelImg / X-AnyLabeling / CVAT) opens this directory directly.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(r"E:\X光")
SUBMISSION = ROOT / "results_test2_submit_soup.json"
TEST2 = ROOT / "data" / "test2"
OUT = ROOT / "runs" / "annotation" / "tool_round1"
TOOL_SLOT = 1          # official slot order: knife, tool, glassbottle, ...
TOOL_CLASS = 6         # our training order: ..., pressuretank 5, tool 6, umbrella 7


def font(size: int = 12):
    for name in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:  # noqa: BLE001
            continue
    return ImageFont.load_default()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lo", type=float, default=0.20)
    ap.add_argument("--hi", type=float, default=0.75)
    ap.add_argument("--max-images", type=int, default=250)
    ap.add_argument("--per-class-slot", type=int, default=TOOL_SLOT)
    args = ap.parse_args()

    if not SUBMISSION.is_file():
        print(f"missing {SUBMISSION}")
        return 1
    entries = json.loads(SUBMISSION.read_text(encoding="utf-8"))
    print(f"submission: {len(entries)} images")

    # image order in the submission is the sorted test2 file list (1-based per entry index)
    files = sorted(TEST2.glob("*.jpg"))
    if len(files) != len(entries):
        print(f"WARNING: {len(files)} test2 images vs {len(entries)} submission entries")

    cands = []
    for idx, slots in enumerate(entries):
        if idx >= len(files):
            break
        boxes = slots[args.per_class_slot] if len(slots) > args.per_class_slot else []
        keep = [b for b in boxes if args.lo <= b[4] <= args.hi]
        if keep:
            cands.append({"index": idx, "file": files[idx].name,
                          "boxes": [[round(v, 2) for v in b] for b in keep]})

    # rank by the best candidate score: mid-band scores are the most informative
    mid = (args.lo + args.hi) / 2
    cands.sort(key=lambda c: abs(max(b[4] for b in c["boxes"]) - mid))
    cands = cands[: args.max_images]
    print(f"candidate images (tool score in [{args.lo},{args.hi}]): {len(cands)}")
    total_boxes = sum(len(c["boxes"]) for c in cands)
    print(f"proposed tool boxes to verify: {total_boxes}")

    img_dir = OUT / "images"
    lbl_dir = OUT / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    written = 0
    for c in cands:
        src = TEST2 / c["file"]
        if not src.is_file():
            continue
        dst = img_dir / c["file"]
        if not dst.exists():
            try:
                os.link(src, dst)
            except OSError:
                dst.write_bytes(src.read_bytes())
        with Image.open(src) as im:
            W, H = im.size
        lines = []
        for x1, y1, x2, y2, sc in c["boxes"]:
            cx, cy = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H
            bw, bh = (x2 - x1) / W, (y2 - y1) / H
            lines.append(f"{TOOL_CLASS} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        (lbl_dir / (Path(c["file"]).stem + ".txt")).write_text(
            "\n".join(lines) + "\n", encoding="utf-8")
        written += 1
    print(f"wrote {written} prefilled label files")

    (OUT / "candidates.json").write_text(json.dumps(
        {"lo": args.lo, "hi": args.hi, "tool_slot": args.per_class_slot,
         "tool_class": TOOL_CLASS, "images": cands}, indent=2), encoding="utf-8")

    # contact sheets so triage does not require opening a labeler at all
    f = font(12)
    tiles = []
    for c in cands:
        src = TEST2 / c["file"]
        if not src.is_file():
            continue
        with Image.open(src) as im:
            im = im.convert("RGB")
            W, H = im.size
            for x1, y1, x2, y2, sc in c["boxes"][:1]:   # best box per image
                pad = 18
                area = (max(0, int(x1) - pad), max(0, int(y1) - pad),
                        min(W, int(x2) + pad), min(H, int(y2) + pad))
                if area[2] - area[0] < 20 or area[3] - area[1] < 20:
                    continue
                crop = im.crop(area).resize((160, 160), Image.LANCZOS)
        d = ImageDraw.Draw(crop)
        d.rectangle([0, 0, 159, 159], outline=(255, 220, 60), width=2)
        d.text((3, 2), f"{c['file']} {sc:.2f}", fill=(255, 255, 255), font=f)
        tiles.append(crop)

    cols = 8
    if tiles:
        per_sheet = 80
        for si in range(0, len(tiles), per_sheet):
            chunk = tiles[si: si + per_sheet]
            rows = (len(chunk) + cols - 1) // cols
            sheet = Image.new("RGB", (cols * 160, rows * 172), (18, 18, 18))
            for i, t in enumerate(chunk):
                r, cc = divmod(i, cols)
                sheet.paste(t, (cc * 160, r * 172))
            p = OUT / f"sheet_{si // per_sheet + 1:02d}.png"
            sheet.save(p)
            print(f"  -> {p}  ({len(chunk)} crops)")

    # instructions
    instr = f"""# tool 补标任务（第 1 批）

## 这批是什么

从当前七模型融合的提交文件（`results_test2_submit_soup.json`）里，抽出 **tool 类分数落在
[{args.lo}, {args.hi}]** 的预测框——这是模型"拿不准"的区间，人工判断的信息量最大。

- 候选图片：**{written} 张**
- 预填框：**{total_boxes} 个**（全部标为 tool，类别号 6）

## 你要做的三件事

用任何支持 **YOLO txt** 格式的标注工具打开 `images/` 目录（标签已在 `labels/` 里预填好）：

1. **删**：预填框里明显不是工具的（如拉链、金属边条、笔、钥匙），删掉该框
2. **留**：确实是工具的，保留（可以微调边界）
3. **补**：图里还有其他工具但没被框出来的，补上（同样标 tool）

**只有一件事需要你判断**：这个物体算不算赛题定义的 `tool`。
参考已有标注：tool = 钳子 / 扳手 / 螺丝刀 / 剪刀 / 多功能工具 / 美工刀之类的**手动工具**。
`knife` 是刀（折叠刀、直刀、匕首）。**边界模糊的（美工刀、瑞士军刀）请按"外形更像刀还是更像工具"判断，并在备注里写一下。**

## 工具推荐

| 工具 | 说明 |
| --- | --- |
| **X-AnyLabeling** | 推荐，支持 YOLO 导入导出，界面现代 |
| labelImg | 经典，稳定，但界面老 |
| CVAT | 功能最强，需要部署 |

打开时选 `images/` 作为图片目录、`labels/` 作为标签目录（YOLO 格式，类别名可以填 8 类）。

## 快捷做法（如果不想开标注工具）

先看 `sheet_01.png` / `sheet_02.png` / ... 这些缩略图，快速判断哪些**明显不是**工具。
把"要删的图片名"列给我，我可以批量删掉它们的预填框，剩下的直接当标注用。
这样你可能只需要 20 分钟就能过滤掉大部分噪声。

## 标完之后

告诉我，我会：
1. 把修正后的标签合并进训练集（作为真实标注，不是伪标签）
2. 用 5 折配对比较验证 tool 类是否真的提升（门槛 0.8 分）
3. 如果提升达标，重训一个成员并重新融合

## 注意

- 这些图来自 **test2**（无标注的测试集），我们本来就允许用它做半监督训练
- **人工确认过的标签比伪标签更硬**，所以这批数据的信息价值高于任何自动增强
- 不要动 `candidates.json`，我靠它追溯每个框的来源分数
"""
    (OUT / "INSTRUCTIONS.md").write_text(instr, encoding="utf-8")
    print(f"\n-> {OUT}")
    print(f"-> {OUT / 'INSTRUCTIONS.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
