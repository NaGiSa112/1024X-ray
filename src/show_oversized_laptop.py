"""Render the oversized `laptop` boxes so a human can judge them.

    python src/show_oversized_laptop.py
    python src/show_oversized_laptop.py --area 0.5

Why this matters: `laptop` has 20 labelled boxes covering more than 80% of the frame
(max 95.2%), while its median box covers 36.8%.  Either those are genuine full-frame
close-ups (the bag contained a laptop photographed very close) or the annotator
outlined a region instead of the object.  The two need opposite fixes, and only eyes
can tell them apart.

The contact sheet puts every oversized box next to a few MEDIAN-sized laptop boxes so
the difference is visible in one view.  Each tile is annotated with the box size and
the share of the frame it covers.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

CLASSES = ["drinkbottle", "glassbottle", "knife", "laptop",
           "metalbottle", "pressuretank", "tool", "umbrella"]
ROOT = Path(r"E:\X光")
IMG = ROOT / "data" / "yolo" / "images" / "train"
LBL = ROOT / "data" / "yolo" / "labels" / "train"
OUT = ROOT / ".tmp" / "oversized_laptop.png"


def collect(threshold: float):
    big, normal = [], []
    for f in sorted(LBL.glob("*.txt")):
        img_path = IMG / f"{f.stem}.jpg"
        if not img_path.exists():
            continue
        with Image.open(img_path) as im:
            W, H = im.size
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            q = line.split()
            ci = int(float(q[0]))
            if CLASSES[ci] != "laptop":
                continue
            cx, cy, bw, bh = map(float, q[1:5])
            area = bw * bh
            rec = (f.stem, (cx - bw / 2) * W, (cy - bh / 2) * H,
                   (cx + bw / 2) * W, (cy + bh / 2) * H, W, H, area)
            if area > threshold:
                big.append(rec)
            else:
                normal.append(rec)
    return big, normal


def tile(rec, size=260):
    stem, x1, y1, x2, y2, W, H, area = rec
    with Image.open(IMG / f"{stem}.jpg") as im:
        im = im.convert("RGB")
        scale = size / max(im.size)
        im = im.resize((max(1, int(im.width * scale)), max(1, int(im.height * scale))),
                       Image.LANCZOS)
    canvas = Image.new("RGB", (size, size + 34), (28, 28, 28))
    canvas.paste(im, ((size - im.width) // 2, 0))
    draw = ImageDraw.Draw(canvas)
    sx, sy = im.width / W, im.height / H
    ox, oy = (size - im.width) // 2, 0
    draw.rectangle([ox + x1 * sx, oy + y1 * sy, ox + x2 * sx, oy + y2 * sy],
                   outline=(255, 60, 60), width=3)
    draw.text((6, size + 2), f"{stem}", fill=(220, 220, 220))
    draw.text((6, size + 16), f"{int(x2-x1)}x{int(y2-y1)} / {W}x{H} = {area*100:.0f}%",
              fill=(255, 200, 80))
    return canvas


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--area", type=float, default=0.8)
    ap.add_argument("--cols", type=int, default=5)
    ap.add_argument("--normal-samples", type=int, default=5)
    args = ap.parse_args()

    big, normal = collect(args.area)
    print(f"oversized laptop boxes (>{args.area*100:.0f}% of frame): {len(big)}")
    print(f"normal laptop boxes available: {len(normal)}")
    if not big:
        print("none found")
        return 1

    big = sorted(big, key=lambda r: -r[7])
    areas = np.array([r[7] for r in normal])
    med = float(np.median(areas))
    normal_sorted = sorted(normal, key=lambda r: abs(r[7] - med))
    picks = normal_sorted[: args.normal_samples]

    tiles = [tile(r) for r in big] + [tile(r) for r in picks]
    cols = args.cols
    rows = (len(tiles) + cols - 1) // cols
    tw = max(t.width for t in tiles)
    th = max(t.height for t in tiles)
    sheet = Image.new("RGB", (cols * tw + (cols + 1) * 6, rows * th + (rows + 1) * 34),
                      (15, 15, 15))
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 8), f"OVERSIZED laptop boxes (red) - top {len(big)} by area "
                      f"| last {len(picks)} tiles = median-size for comparison",
              fill=(120, 255, 160))
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        x = 6 + c * (tw + 6)
        y = 34 + r * (th + 6)
        if i == len(big):
            draw.text((x, y + th + 4), "--- normal ---", fill=(120, 255, 160))
        sheet.paste(t, (x, y))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(OUT)
    print(f"-> {OUT}  ({sheet.width}x{sheet.height})")
    print("\nlist:")
    for r in big:
        print(f"  {r[0]}  box {int(r[3]-r[1])}x{int(r[4]-r[2])} in {r[5]}x{r[6]}  {r[7]*100:.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
