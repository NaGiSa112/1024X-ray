"""Render the ground-truth instances of a class ordered by the confidence the fusion gives them.

    python src/show_lowscore_instances.py --class drinkbottle
    python src/show_lowscore_instances.py --class pressuretank --n 16

Why.  Per-class NMS merging produced no gain (+0.0005), which rules out duplicate boxes as the
reason for drinkbottle's 0.652 AP.  The remaining clue is that the true-class score for already
correctly-detected boxes has a p10 near 0.010: roughly one instance in six is found but almost
never ranked above the false positives, and because AP is a ranking metric those instances are
effectively lost even though the box is right.

Those instances share whatever property the model failed to learn.  This script sorts the class's
ground truths by the confidence assigned to them and renders the worst ones with their score and
pixel size, so the property (shape? occlusion? size? unusual object?) can be seen rather than
guessed.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(r"E:\X光")
CLASSES = ["drinkbottle", "glassbottle", "knife", "laptop",
           "metalbottle", "pressuretank", "tool", "umbrella"]
RUN = ROOT / "runs" / "audit" / "ensemble" / "20261201_152153_F-B-H1-D-G-S2-SOUP"
VAL = ROOT / "data" / "yolo_night75b" / "images" / "val"
OUT = ROOT / ".tmp"


def iou(a, b) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax1 + aw, bx1 + bw), min(ay1 + ah, by1 + bh)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--class", dest="cls", default="drinkbottle")
    ap.add_argument("--n", type=int, default=18)
    args = ap.parse_args()

    gt = json.loads((RUN / "gt.json").read_text(encoding="utf-8"))
    preds = json.loads((RUN / "preds_fused_iou55.json").read_text(encoding="utf-8"))
    cls = args.cls
    by_img = collections.defaultdict(list)
    for p in preds:
        by_img[p["image_id"]].append(p)

    items = []
    for a in gt["annotations"]:
        if a["category_id"] != cls:
            continue
        plist = [p for p in by_img.get(a["image_id"], []) if p["category_id"] == cls]
        best = None
        for p in plist:
            v = iou(a["bbox"], p["bbox"])
            if best is None or v > best[0]:
                best = (v, p)
        score = best[1]["score"] if best else 0.0
        hit = best[0] if best else 0.0
        items.append({"image_id": a["image_id"], "bbox": a["bbox"],
                      "score": score, "iou": hit})
    items.sort(key=lambda r: r["score"])
    print(f"{cls}: {len(items)} GT boxes")
    lo = [r for r in items if r["score"] < 0.05]
    print(f"  score < 0.05 : {len(lo)} ({len(lo)/len(items)*100:.0f}%)")
    print(f"  score < 0.20 : {sum(1 for r in items if r['score'] < 0.20)}")
    print(f"  score >= 0.50: {sum(1 for r in items if r['score'] >= 0.50)}")
    for r in items[:6]:
        print(f"    low: img {r['image_id']} score {r['score']:.4f} bestIoU {r['iou']:.2f} "
              f"box {[round(v,1) for v in r['bbox']]}")

    files = {im["id"]: im["file_name"] for im in gt["images"]}
    picks = items[: args.n]
    try:
        f = ImageFont.truetype("segoeui.ttf", 11)
    except Exception:  # noqa: BLE001
        f = ImageFont.load_default()

    tiles = []
    for r in picks:
        p = VAL / files[r["image_id"]]
        if not p.is_file():
            continue
        with Image.open(p) as im:
            im = im.convert("RGB")
            W, H = im.size
            x, y, w, h = r["bbox"]
            pad = int(max(w, h) * 0.4) + 8
            box = (max(0, int(x - pad)), max(0, int(y - pad)),
                   min(W, int(x + w + pad)), min(H, int(y + h + pad)))
            if box[2] - box[0] < 20 or box[3] - box[1] < 20:
                continue
            crop = im.crop(box).resize((180, 180), Image.LANCZOS)
        d = ImageDraw.Draw(crop)
        d.rectangle([0, 0, 179, 179], outline=(255, 90, 90), width=2)
        d.text((3, 2), f"s={r['score']:.3f} {int(w)}x{int(h)}", fill=(255, 255, 255), font=f)
        tiles.append(crop)

    cols = 6
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 180, rows * 194 + 14), (16, 16, 16))
    ImageDraw.Draw(sheet).text((4, 2), f"{cls}: lowest-confidence GT instances",
                              fill=(255, 200, 120))
    for i, t in enumerate(tiles):
        r_, c_ = divmod(i, cols)
        sheet.paste(t, (c_ * 180, 14 + r_ * 194))
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"lowscore_{cls}.png"
    sheet.save(path)
    print(f"-> {path}  ({len(tiles)} tiles)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
