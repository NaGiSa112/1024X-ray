"""Generate human review sheets for label-quality problems (CPU only).

    python src/make_review_sheets.py --tool-knife
    python src/make_review_sheets.py --conflicts
    python src/make_review_sheets.py --all

Why these two sheets first.  On 2026-11-30 a full inventory of data weaknesses ranked
them, and the top two that a human can actually settle are:

  1. Class-definition consistency between `knife` and `tool`.  The competition's two
     classes overlap physically (utility knives, scissors, multi-tools).  If our own
     annotations draw the line inconsistently, no amount of extra data or extra models
     can fix it, and every per-class AP number is measuring noise.  `tool` has only 126
     instances, so ALL of them fit on one sheet -- the check is exhaustive, not sampled.
  2. The 86 duplicate groups whose class counts differ, i.e. the same image labelled with
     contradictory classes.  231 redundant images carry 86 contradictions; the deletion
     experiment (equal epochs, same 489-image split) showed deleting them costs -2.22, so
     the fix is to decide which copy is right, not to drop them.

Output goes to runs/audit/review/ as PNGs that can be judged by eye without any tooling.
No GPU, no model inference, no network.
"""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(r"E:\X光")
IMG = ROOT / "data" / "yolo" / "images" / "train"
LBL = ROOT / "data" / "yolo" / "labels" / "train"
OUT = ROOT / "runs" / "audit" / "review"
CLASSES = ["drinkbottle", "glassbottle", "knife", "laptop",
           "metalbottle", "pressuretank", "tool", "umbrella"]
COLORS = {
    "drinkbottle": (80, 200, 255), "glassbottle": (80, 255, 160),
    "knife": (255, 90, 90), "laptop": (255, 200, 80),
    "metalbottle": (180, 140, 255), "pressuretank": (255, 140, 220),
    "tool": (255, 255, 90), "umbrella": (140, 255, 255),
}


def font(size: int = 13):
    for name in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:  # noqa: BLE001
            continue
    return ImageFont.load_default()


def read_boxes(stem: str):
    lbl = LBL / f"{stem}.txt"
    out = []
    if not lbl.exists():
        return out
    for line in lbl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        q = line.split()
        out.append((int(float(q[0])), *map(float, q[1:5])))
    return out


def crop_with_box(stem: str, box, size: int = 150, pad: int = 14):
    cid, cx, cy, bw, bh = box
    p = IMG / f"{stem}.jpg"
    if not p.exists():
        return None
    with Image.open(p) as im:
        im = im.convert("RGB")
        W, H = im.size
        x1, y1 = int((cx - bw / 2) * W), int((cy - bh / 2) * H)
        x2, y2 = int((cx + bw / 2) * W), int((cy + bh / 2) * H)
        area = (max(0, x1 - pad), max(0, y1 - pad), min(W, x2 + pad), min(H, y2 + pad))
        if area[2] - area[0] < 12 or area[3] - area[1] < 12:
            return None
        crop = im.crop(area).resize((size, size), Image.LANCZOS)
    d = ImageDraw.Draw(crop)
    name = CLASSES[cid]
    d.rectangle([0, 0, size - 1, size - 1], outline=COLORS[name], width=3)
    d.text((3, 2), f"{stem} {name[:6]}", fill=(255, 255, 255), font=font(11))
    return crop


def sheet_tool_knife() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    f = font(14)
    for cls_name in ("tool", "knife"):
        cid = CLASSES.index(cls_name)
        items = []
        for lbl in sorted(LBL.glob("*.txt")):
            for box in read_boxes(lbl.stem):
                if box[0] == cid:
                    items.append((lbl.stem, box))
        if not items:
            print(f"  {cls_name}: none")
            continue
        cols, size = 12, 150
        rows = (len(items) + cols - 1) // cols
        head = 30
        sheet = Image.new("RGB", (cols * size, head + rows * (size + 16)), (18, 18, 18))
        d = ImageDraw.Draw(sheet)
        d.text((6, 6), f"ALL {len(items)} `{cls_name}` instances in the training set "
                       f"({len({s for s, _ in items})} images) -- judge each: is it really {cls_name}?",
               fill=(120, 255, 160), font=f)
        for i, (stem, box) in enumerate(items):
            r, c = divmod(i, cols)
            tile = crop_with_box(stem, box, size)
            if tile:
                sheet.paste(tile, (c * size, head + r * (size + 16)))
        out = OUT / f"all_{cls_name}.png"
        sheet.save(out)
        print(f"  {cls_name}: {len(items)} instances -> {out}  ({sheet.width}x{sheet.height})")
    return 0


def sheet_conflicts() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    summary = ROOT / "runs" / "audit" / "conflicts" / "summary.csv"
    if not summary.is_file():
        print(f"missing {summary}")
        return 1
    rows = list(csv.DictReader(summary.read_text(encoding="utf-8-sig").splitlines()))
    target = [r for r in rows if r.get("severity") == "class_mismatch"]
    print(f"class_mismatch groups: {len(target)}")
    f = font(13)
    written = 0
    for gi, row in enumerate(target):
        stems = [s.strip() for s in str(row.get("stems", "")).split(",") if s.strip()]
        if not stems:
            continue
        tiles = []
        for stem in stems:
            p = IMG / f"{stem}.jpg"
            if not p.exists():
                continue
            with Image.open(p) as im:
                im = im.convert("RGB")
                W, H = im.size
                s = 320 / max(W, H)
                im = im.resize((max(1, int(W * s)), max(1, int(H * s))), Image.LANCZOS)
            d = ImageDraw.Draw(im)
            boxes = read_boxes(stem)
            for cid, cx, cy, bw, bh in boxes:
                name = CLASSES[cid]
                x1, y1 = (cx - bw / 2) * im.width, (cy - bh / 2) * im.height
                x2, y2 = (cx + bw / 2) * im.width, (cy + bh / 2) * im.height
                d.rectangle([x1, y1, x2, y2], outline=COLORS[name], width=3)
                d.text((x1 + 2, max(0, y1 - 14)), name[:9], fill=COLORS[name], font=f)
            counts = collections.Counter(CLASSES[c] for c, *_ in boxes)
            d.text((4, 4), f"{stem}  {dict(counts)}", fill=(255, 255, 255), font=f)
            tiles.append(im)
        if len(tiles) < 2:
            continue
        width = sum(t.width for t in tiles) + 8 * (len(tiles) - 1) + 12
        height = max(t.height for t in tiles) + 44
        sheet = Image.new("RGB", (width, height), (18, 18, 18))
        d = ImageDraw.Draw(sheet)
        d.text((6, 4), f"conflict group {gi+1}/{len(target)} -- same image content, DIFFERENT "
                       f"class counts. Which labelling is correct?", fill=(255, 220, 90), font=f)
        d.text((6, 22), f"max_dev_px {row.get('max_dev_px','?')}   box_counts {row.get('box_counts','?')}",
               fill=(180, 180, 180), font=f)
        x = 6
        for t in tiles:
            sheet.paste(t, (x, 42))
            x += t.width + 8
        sheet.save(OUT / f"conflict_{gi+1:03d}.png")
        written += 1
    print(f"  wrote {written} conflict sheets -> {OUT}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tool-knife", action="store_true")
    ap.add_argument("--conflicts", action="store_true")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    if args.all or args.tool_knife:
        sheet_tool_knife()
    if args.all or args.conflicts:
        sheet_conflicts()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
