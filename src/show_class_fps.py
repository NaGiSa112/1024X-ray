"""Render the highest-confidence false positives of a class, to tell label gaps from real errors.

    python src/show_class_fps.py --class drinkbottle --n 24
    python src/show_class_fps.py --class knife --n 24

Why.  drinkbottle scores 0.650 AP while metalbottle scores 0.983 on comparable data (1,479 vs
1,134 training boxes).  A gap that large is unlikely to be pure model weakness, and the earlier
confusion analysis ruled out class mix-ups (only 4 of 150 boxes were matched by a wrong class).
That leaves three possibilities, and they need completely different fixes:

  * LABEL GAP -- the predicted bottle is real but unlabelled. Fix: annotate. This would raise AP
    substantially and is the only remaining cheap source of points.
  * DUPLICATE -- a second box on an already-labelled object. Fix: per-class NMS (already tried,
    +0.0005, so unlikely).
  * GENUINE FALSE POSITIVE -- a bottle-shaped non-bottle. Fix: nothing cheap; it is model error.

This renders the top-scoring unmatched predictions with their confidence and pixel size, so the
cause can be seen rather than argued about.  R2's review explicitly asked for this check on the
weak classes, and it was never done for the classes with the most headroom.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(r"E:\X光")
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
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--min-conf", type=float, default=0.25)
    args = ap.parse_args()

    gt = json.loads((RUN / "gt.json").read_text(encoding="utf-8"))
    preds = json.loads((RUN / "preds_fused_iou55.json").read_text(encoding="utf-8"))
    files = {im["id"]: im["file_name"] for im in gt["images"]}

    gt_by = collections.defaultdict(list)
    for a in gt["annotations"]:
        gt_by[a["image_id"]].append(a)

    fps = []
    for p in preds:
        if p["category_id"] != args.cls or p["score"] < args.min_conf:
            continue
        # matched if it overlaps ANY ground truth of ANY class at IoU>=0.5
        matched = any(iou(p["bbox"], a["bbox"]) >= 0.5 for a in gt_by.get(p["image_id"], []))
        if not matched:
            fps.append(p)
    fps.sort(key=lambda p: -p["score"])
    fps = fps[: args.n]
    print(f"{args.cls}: unmatched predictions with score >= {args.min_conf}: {len(fps)} shown")
    for p in fps[:8]:
        print(f"    img {p['image_id']:>3} score {p['score']:.3f} "
              f"size {p['bbox'][2]:.0f}x{p['bbox'][3]:.0f}")

    try:
        f = ImageFont.truetype("segoeui.ttf", 12)
    except Exception:  # noqa: BLE001
        f = ImageFont.load_default()

    tiles = []
    for p in fps:
        path = VAL / files[p["image_id"]]
        if not path.is_file():
            continue
        with Image.open(path) as im:
            im = im.convert("RGB")
            W, H = im.size
            x, y, w, h = p["bbox"]
            pad = int(max(w, h) * 0.5) + 10
            box = (max(0, int(x - pad)), max(0, int(y - pad)),
                   min(W, int(x + w + pad)), min(H, int(y + h + pad)))
            if box[2] - box[0] < 20 or box[3] - box[1] < 20:
                continue
            crop = im.crop(box).resize((190, 190), Image.LANCZOS)
        d = ImageDraw.Draw(crop)
        d.rectangle([0, 0, 189, 189], outline=(255, 80, 80), width=2)
        d.text((3, 2), f"img{p['image_id']} {p['score']:.2f}", fill=(255, 255, 255), font=f)
        d.text((3, 15), f"{int(w)}x{int(h)}px", fill=(255, 220, 120), font=f)
        tiles.append(crop)

    cols = 6
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 190, rows * 204 + 16), (16, 16, 16))
    ImageDraw.Draw(sheet).text(
        (4, 2), f"{args.cls}: top unmatched predictions (are these real bottles?)",
        fill=(255, 200, 120))
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet.paste(t, (c * 190, 16 + r * 204))
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"fps_{args.cls}.png"
    sheet.save(path)
    print(f"-> {path}  ({len(tiles)} tiles)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
