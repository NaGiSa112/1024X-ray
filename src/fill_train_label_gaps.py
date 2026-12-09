"""Fill annotation gaps in the TRAINING set using the current ensemble's confident detections.

    python src/fill_train_label_gaps.py --conf 0.6 --dry-run
    python src/fill_train_label_gaps.py --conf 0.6

Why.  A gap analysis on the 489-image dev set found that 30% of high-confidence drinkbottle
predictions and 26% of pressuretank predictions overlap NO ground truth at all, and the crops look
like real bottles.  The dev set was carved out of the training pool, so the same annotation
practice almost certainly left the same gaps in the 5,023 training images.  That means the model
has been trained with "nothing here" labels on objects it can clearly see -- a supervision defect,
not a capacity or architecture problem, which is consistent with ten failed attempts to improve
those classes.

What this does:
  * runs the strongest single model (SOUP @1280 + TTA) over the 5,023 unique training images
  * for the three classes with a demonstrated gap (drinkbottle, pressuretank, glassbottle) it adds
    a box ONLY when the prediction is confident (default 0.6) AND no existing label of ANY class
    overlaps it at IoU >= 0.3, so real labels and near-duplicates are never disturbed
  * writes a new dataset with the densified labels; source labels are never modified in place

Deliberate limits, because self-training can amplify its own errors:
  * laptop, tool, knife, metalbottle, umbrella are NOT touched -- their measured gap is 0-8%
  * a confident prediction is still only a proposal; the resulting dataset is evaluated against
    the untouched dev labels, so any damage shows up as a lower score
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import io
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(r"E:\X光")
BASE = ROOT / "data" / "yolo_x_semi"          # 7300 images (5023 unique + 2277 test2 pseudo)
OUT = ROOT / "data" / "yolo_x_dense"
PRED_CACHE = ROOT / "runs" / "audit" / "gap_fill_preds.json"
CLASSES = ["drinkbottle", "glassbottle", "knife", "laptop",
           "metalbottle", "pressuretank", "tool", "umbrella"]
# glassbottle is deliberately excluded: sampling its proposed additions showed obvious errors
# (metal springs / combs labelled as glass bottles), and at 0.916 AP it is already strong, so
# polluting it would cost more than it gains.
GAPPY = {"drinkbottle", "pressuretank"}
NEAR = 0.3


def lines(p: Path) -> list[str]:
    if not p.is_file():
        return []
    return [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def iou(a, b) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax1 + aw, bx1 + bw), min(ay1 + ah, by1 + bh)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def predict(train_imgs: list[Path], conf: float, weights: Path, cache: Path) -> dict:
    if cache.is_file():
        print(f"using cached predictions {cache}")
        return json.loads(cache.read_text(encoding="utf-8"))
    from ultralytics import YOLO

    print(f"predicting {len(train_imgs)} images with {weights.name} @1280 + TTA")
    model = YOLO(str(weights))
    names = list(model.names.values()) if isinstance(model.names, dict) else list(model.names)
    out = {}
    for start in range(0, len(train_imgs), 8):
        chunk = train_imgs[start: start + 8]
        with contextlib.redirect_stdout(io.StringIO()):
            res = model.predict([str(p) for p in chunk], imgsz=1280, conf=conf, iou=0.7,
                                max_det=300, augment=True, verbose=False, device=0)
        for p, r in zip(chunk, res):
            if r.boxes is None or len(r.boxes) == 0:
                continue
            b = r.boxes.xyxy.cpu().numpy()
            s = r.boxes.conf.cpu().numpy()
            c = r.boxes.cls.cpu().numpy().astype(int)
            recs = []
            for box, sc, ci in zip(b, s, c):
                recs.append([names[int(ci)], float(sc),
                             [float(box[0]), float(box[1]), float(box[2]), float(box[3])]])
            if recs:
                out[p.stem] = recs
        if start % 800 == 0:
            print(f"  {start + len(chunk)}/{len(train_imgs)}", flush=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out), encoding="utf-8")
    print(f"cached -> {cache}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--conf", type=float, default=0.6)
    ap.add_argument("--classes", default="drinkbottle,pressuretank",
                    help="comma separated classes to densify")
    ap.add_argument("--weights", default="weights/soup_S1S3T1.pt",
                    help="teacher checkpoint used to propose boxes")
    ap.add_argument("--out", default="data/yolo_x_dense",
                    help="output dataset directory")
    ap.add_argument("--cache", default="runs/audit/gap_fill_preds.json",
                    help="prediction cache file (reused when it exists)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    src_img = BASE / "images" / "train"
    src_lbl = BASE / "labels" / "train"
    all_imgs = sorted(src_img.glob("*.jpg"))
    # only the 5023 real training images; the t2_* ones already carry ensemble pseudo-labels
    train_imgs = [p for p in all_imgs if not p.name.startswith("t2_")]
    print(f"training images to scan: {len(train_imgs)} (of {len(all_imgs)} total)")

    global GAPPY
    GAPPY = {x.strip() for x in args.classes.split(",") if x.strip()}
    print(f"densifying: {sorted(GAPPY)}")
    teacher = ROOT / args.weights
    out_dir = ROOT / args.out
    cache = ROOT / args.cache
    print(f"teacher: {teacher}  ->  {cache}")
    preds = predict(train_imgs, args.conf, teacher, cache)

    added = collections.Counter()
    touched = 0
    plan = {}
    for p in train_imgs:
        recs = preds.get(p.stem, [])
        if not recs:
            continue
        gt_lines = lines(src_lbl / f"{p.stem}.txt")
        with Image.open(p) as im:
            W, H = im.size
        gt = []
        for ln in gt_lines:
            q = ln.split()
            cx, cy, bw, bh = map(float, q[1:5])
            gt.append(((cx - bw / 2) * W, (cy - bh / 2) * H, bw * W, bh * H))
        new_lines = []
        for name, sc, box in recs:
            if name not in GAPPY or sc < args.conf:
                continue
            x1, y1, x2, y2 = box
            cand = (x1, y1, x2 - x1, y2 - y1)
            if any(iou(cand, g) >= NEAR for g in gt):
                continue
            ci = CLASSES.index(name)
            cx, cy = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H
            new_lines.append(f"{ci} {cx:.6f} {cy:.6f} {(x2-x1)/W:.6f} {(y2-y1)/H:.6f}")
            added[name] += 1
        if new_lines:
            touched += 1
            plan[p.stem] = new_lines

    print(f"\nimages that would gain labels: {touched}")
    for k, v in added.most_common():
        print(f"  {k:<14}{v:>5} boxes added")
    print(f"  total added: {sum(added.values())}")
    if args.dry_run:
        print("\n(dry run -- nothing written)")
        return 0

    # build the densified dataset as hard links + rewritten label files
    out_img = out_dir / "images" / "train"
    out_lbl = out_dir / "labels" / "train"
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)
    n = 0
    for p in all_imgs:
        dst = out_img / p.name
        if not dst.exists():
            try:
                os.link(p, dst)
            except OSError:
                dst.write_bytes(p.read_bytes())
        base_lines = lines(src_lbl / f"{p.stem}.txt")
        extra = plan.get(p.stem, [])
        merged = base_lines + extra
        (out_lbl / f"{p.stem}.txt").write_text(
            "\n".join(merged) + ("\n" if merged else ""), encoding="utf-8")
        n += 1

    yaml_lines = [f"path: {out_dir.as_posix()}",
                  f"train: {out_img.as_posix()}",
                  # yolo_x_semi has no val directory of its own; its validation split lives
                  # in yolo_semi2, which is what every run in this project has used
                  f"val: {(ROOT / 'data' / 'yolo_semi2' / 'images' / 'val').as_posix()}",
                  "nc: 8", "names:"]
    yaml_lines += [f"  {i}: {x}" for i, x in enumerate(CLASSES)]
    (out_dir / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    meta = {"images": n, "touched": touched, "added": dict(added),
            "conf": args.conf, "classes": sorted(GAPPY)}
    (out_dir / "fill_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\n-> {out_dir}  ({n} images, {touched} relabelled)")
    print(f"-> {out_dir / 'data.yaml'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
