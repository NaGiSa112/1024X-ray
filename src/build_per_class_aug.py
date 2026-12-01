"""Per-class offline augmentation: a different transform for each class's weakness.

    python src/build_per_class_aug.py --fraction 0.4 --cap 500
    python src/build_per_class_aug.py --dry-run

Rationale, one transform per measured failure mode (all figures from this project's audit):

    class          evidence                                   transform
    tool           126 boxes in 97 images (1.9% of the set)     copy-paste instance into another image
    knife          384 boxes, aspect max 7.3                   rotate +-35 deg
    umbrella       aspect p90 4.30, max 7.85 (most elongated)  rotate +-35 deg
    glassbottle    aspect max 8.72, 4% boxes < 32 px          rotate +-25 deg
    pressuretank   bimodal size (24% tiny, 20% huge)          scale 0.8-1.25 + rotate +-20 deg
    drinkbottle    low-density, invisible not misclassified   brightness/gamma jitter
    metalbottle    medium size, moderate aspect               rotate +-20 deg + brightness
    laptop         large objects, orientation fixed           hflip + brightness

Why offline rather than ultralytics' online pipeline: ultralytics applies one global
augmentation policy to every sample, so it cannot rotate elongated classes more than round
ones, or copy-paste only the rarest class.  Doing it offline also keeps the existing
recipe (mosaic/scale/flipud) untouched, so any difference comes from the added samples.

Samples are ADDED, not substituted, and val is never touched.  The per-class transform for
an image carrying several classes is the one belonging to the rarest class present, since
that is the class the sample was chosen for.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

ROOT = Path(r"E:\X光")
IMG = ROOT / "data" / "yolo" / "images" / "train"
LBL = ROOT / "data" / "yolo" / "labels" / "train"
DST = ROOT / "data" / "yolo_classaug"
CLASSES = ["drinkbottle", "glassbottle", "knife", "laptop",
           "metalbottle", "pressuretank", "tool", "umbrella"]

# rarest first: the transform an image receives is the one for its rarest class
RARITY = ["tool", "laptop", "knife", "umbrella", "pressuretank",
          "metalbottle", "drinkbottle", "glassbottle"]

TRANSFORM = {
    "tool": "copypaste",
    "knife": "rotate35",
    "umbrella": "rotate35",
    "glassbottle": "rotate25",
    "pressuretank": "scale_rotate20",
    "drinkbottle": "brightness",
    "metalbottle": "rotate20_bright",
    "laptop": "hflip_bright",
}


def read_boxes(stem: str):
    lbl = LBL / f"{stem}.txt"
    out = []
    if not lbl.exists():
        return out
    for line in lbl.read_text(encoding="utf-8").splitlines():
        if line.strip():
            q = line.split()
            out.append([int(float(q[0])), *map(float, q[1:5])])
    return out


def to_xyxy(boxes, W, H):
    out = []
    for c, cx, cy, bw, bh in boxes:
        out.append([c, (cx - bw / 2) * W, (cy - bh / 2) * H,
                    (cx + bw / 2) * W, (cy + bh / 2) * H])
    return out


def to_yolo(xyxy, W, H):
    lines = []
    for c, x1, y1, x2, y2 in xyxy:
        x1, x2 = max(0.0, min(x1, W)), max(0.0, min(x2, W))
        y1, y2 = max(0.0, min(y1, H)), max(0.0, min(y2, H))
        w, h = x2 - x1, y2 - y1
        if w < 3 or h < 3:
            continue
        cx, cy = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H
        lines.append(f"{c} {cx:.6f} {cy:.6f} {w/W:.6f} {h/H:.6f}")
    return lines


def rotate_box(x1, y1, x2, y2, angle, W, H):
    """Rotate an axis-aligned box about the image centre, return the AABB of the result."""
    a = math.radians(angle)
    ca, sa = math.cos(a), math.sin(a)
    cx0, cy0 = W / 2, H / 2
    pts = []
    for px, py in ((x1, y1), (x2, y1), (x2, y2), (x1, y2)):
        dx, dy = px - cx0, py - cy0
        pts.append((cx0 + dx * ca - dy * sa, cy0 + dx * sa + dy * ca))
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def aug_rotate(im, boxes, angle):
    W, H = im.size
    out_im = im.rotate(angle, resample=Image.BICUBIC, expand=False)
    xyxy = to_xyxy(boxes, W, H)
    new = []
    for c, x1, y1, x2, y2 in xyxy:
        bx = rotate_box(x1, y1, x2, y2, angle, W, H)
        new.append([c, *bx])
    return out_im, new


def aug_hflip(im, boxes):
    W, H = im.size
    out_im = im.transpose(Image.FLIP_LEFT_RIGHT)
    new = [[c, W - x2, y1, W - x1, y2] for c, x1, y1, x2, y2 in to_xyxy(boxes, W, H)]
    return out_im, new


def aug_brightness(im, boxes, factor=None):
    f = factor if factor is not None else random.uniform(0.72, 1.35)
    return ImageEnhance.Brightness(im).enhance(f), to_xyxy(boxes, *im.size)


def aug_scale(im, boxes, factor):
    """Scale object size by `factor` while keeping the canvas size.

    PIL's resize(box=...) rejects a crop rectangle that leaves the image, which happens
    as soon as factor < 1 (zooming out).  Scaling the resized content onto a same-size
    canvas works in both directions and keeps the box mapping affine.
    """
    W, H = im.size
    nw, nh = max(1, int(round(W * factor))), max(1, int(round(H * factor)))
    small = im.resize((nw, nh), Image.BICUBIC)
    out_im = Image.new("RGB", (W, H), (0, 0, 0))
    ox, oy = (W - nw) // 2, (H - nh) // 2
    out_im.paste(small, (ox, oy))
    new = []
    for c, x1, y1, x2, y2 in to_xyxy(boxes, W, H):
        new.append([c, x1 * factor + ox, y1 * factor + oy,
                    x2 * factor + ox, y2 * factor + oy])
    return out_im, new


def copypaste_instance(src_stem, tool_box, bg_stem, rng):
    """Paste one tool instance onto another image, keeping every existing label."""
    src_p = IMG / f"{src_stem}.jpg"
    bg_p = IMG / f"{bg_stem}.jpg"
    if not src_p.exists() or not bg_p.exists():
        return None
    with Image.open(src_p) as s:
        s = s.convert("RGB")
        SW, SH = s.size
        c, cx, cy, bw, bh = tool_box
        x1, y1 = int((cx - bw / 2) * SW), int((cy - bh / 2) * SH)
        x2, y2 = int((cx + bw / 2) * SW), int((cy + bh / 2) * SH)
        pad = 6
        crop_box = (max(0, x1 - pad), max(0, y1 - pad), min(SW, x2 + pad), min(SH, y2 + pad))
        if crop_box[2] - crop_box[0] < 16 or crop_box[3] - crop_box[1] < 16:
            return None
        inst = s.crop(crop_box).convert("RGBA")
    with Image.open(bg_p) as b:
        bg = b.convert("RGB")
        W, H = bg.size
    bg_boxes = read_boxes(bg_stem)
    bg_xyxy = to_xyxy(bg_boxes, W, H)

    iw, ih = inst.size
    if iw > W * 0.9 or ih > H * 0.9:
        return None
    for _ in range(12):
        px = rng.randint(0, max(1, W - iw))
        py = rng.randint(0, max(1, H - ih))
        cand = (px, py, px + iw, py + ih)
        ok = True
        for _, bx1, by1, bx2, by2 in bg_xyxy:
            ix1, iy1 = max(cand[0], bx1), max(cand[1], by1)
            ix2, iy2 = min(cand[2], bx2), min(cand[3], by2)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            if inter > 0.25 * iw * ih:
                ok = False
                break
        if not ok:
            continue
        # feathered alpha so the paste does not create a hard seam
        mask = Image.new("L", (iw, ih), 0)
        ImageDraw.Draw(mask).rectangle([pad, pad, iw - pad, ih - pad], fill=255)
        mask = mask.filter(ImageFilter.GaussianBlur(3))
        bg.paste(inst, (px, py), mask)
        # the pasted object's own box is the inner rectangle (excluding the feather)
        new = bg_xyxy + [[CLASSES.index("tool"), px + pad, py + pad,
                          px + iw - pad, py + ih - pad]]
        return bg, new
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fraction", type=float, default=0.4,
                    help="share of each class's images to augment")
    ap.add_argument("--cap", type=int, default=500, help="max augmented images per class")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    random.seed(args.seed)

    # index images per class
    by_class = collections.defaultdict(list)
    for lbl in sorted(LBL.glob("*.txt")):
        if not (IMG / f"{lbl.stem}.jpg").exists():
            continue
        seen = {b[0] for b in read_boxes(lbl.stem)}
        for ci in seen:
            by_class[CLASSES[ci]].append(lbl.stem)

    out_img = DST / "images" / "train"
    out_lbl = DST / "labels" / "train"
    if not args.dry_run:
        out_img.mkdir(parents=True, exist_ok=True)
        out_lbl.mkdir(parents=True, exist_ok=True)

    taken: set[str] = set()
    counts = collections.Counter()
    written = 0
    bg_pool = [s for s in by_class["glassbottle"]]

    for cls in RARITY:
        stems = by_class[cls]
        pick = stems[: max(1, int(len(stems) * args.fraction))]
        pick = pick[: args.cap]
        tf = TRANSFORM[cls]
        made = 0
        for stem in pick:
            if f"{cls}:{stem}" in taken:
                continue
            taken.add(f"{cls}:{stem}")
            boxes = read_boxes(stem)
            if not boxes:
                continue
            try:
                with Image.open(IMG / f"{stem}.jpg") as im:
                    im = im.convert("RGB")
                    W, H = im.size
                    if tf == "copypaste":
                        tools = [b for b in boxes if CLASSES[b[0]] == "tool"]
                        if not tools:
                            continue
                        bg = rng.choice(bg_pool)
                        res = copypaste_instance(stem, rng.choice(tools), bg, rng)
                        if res is None:
                            continue
                        out_im, xyxy = res
                        W, H = out_im.size
                    elif tf == "rotate35":
                        out_im, xyxy = aug_rotate(im, boxes, rng.uniform(-35, 35))
                    elif tf == "rotate25":
                        out_im, xyxy = aug_rotate(im, boxes, rng.uniform(-25, 25))
                    elif tf == "rotate20_bright":
                        out_im, xyxy = aug_rotate(im, boxes, rng.uniform(-20, 20))
                        out_im, xyxy = aug_brightness(out_im, _xyxy_to_boxes(xyxy, *out_im.size))
                    elif tf == "scale_rotate20":
                        out_im, xyxy = aug_scale(im, boxes, rng.uniform(0.8, 1.25))
                        out_im, xyxy = aug_rotate(out_im, _xyxy_to_boxes(xyxy, *out_im.size),
                                                  rng.uniform(-20, 20))
                    elif tf == "brightness":
                        out_im, xyxy = aug_brightness(im, boxes)
                    elif tf == "hflip_bright":
                        out_im, xyxy = aug_hflip(im, boxes)
                        out_im, xyxy = aug_brightness(out_im, _xyxy_to_boxes(xyxy, *out_im.size))
                    else:
                        continue
            except Exception as exc:  # noqa: BLE001
                print(f"  {cls}/{stem}: {type(exc).__name__}: {exc}")
                continue

            lines = to_yolo(xyxy, *out_im.size)
            if not lines:
                continue
            if not args.dry_run:
                name = f"aug{cls[:4]}_{stem}"
                out_im.save(out_img / f"{name}.jpg", quality=95)
                (out_lbl / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            made += 1
            written += 1
        counts[cls] = made
        print(f"  {cls:<14}{tf:<16}{made:>4} augmented images")

    print(f"\ntotal augmented images: {written}  (base train 5628)")

    if not args.dry_run:
        yaml_lines = [f"path: {DST.as_posix()}",
                      "train:",
                      f"  - {(ROOT / 'data/yolo_night75b/images/train').as_posix()}",
                      f"  - {out_img.as_posix()}",
                      f"val: {(ROOT / 'data/yolo_night75b/images/val').as_posix()}",
                      "nc: 8", "names:"]
        yaml_lines += [f"  {i}: {n}" for i, n in enumerate(CLASSES)]
        (DST / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
        (DST / "aug_meta.json").write_text(json.dumps(
            {"fraction": args.fraction, "cap": args.cap,
             "transforms": TRANSFORM, "per_class": dict(counts),
             "total": written}, indent=2), encoding="utf-8")
        print(f"-> {DST / 'data.yaml'}")
    return 0


def _xyxy_to_boxes(xyxy, W, H):
    """Convert xyxy back to the (cls, cx, cy, bw, bh) form the aug helpers expect."""
    out = []
    for c, x1, y1, x2, y2 in xyxy:
        out.append([c, (x1 + x2) / 2 / W, (y1 + y2) / 2 / H,
                    max(0.0, (x2 - x1) / W), max(0.0, (y2 - y1) / H)])
    return out


if __name__ == "__main__":
    raise SystemExit(main())
