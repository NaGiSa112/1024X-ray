"""Explain, for one ground-truth box, which fused cluster wins and why.

    python src/debug_fused_box.py --img 67 --class drinkbottle --box 72,186,69,150

Why.  The weakest class has correctly-matched boxes carrying fused scores near 1e-4 while
individual members score up to 0.9.  Two different mechanisms can produce that and they need
opposite fixes:

  A. the high-score cluster exists but its averaged box drifted away from the ground truth
     (IoU < 0.5), while a separate low-score duplicate happens to land closer
     -> the problem is coordinate averaging, not scoring
  B. the high-score cluster does cover the ground truth, but the scoring rule divides by the
     number of models, crushing a singleton or two-model vote
     -> the problem is the score rule

This prints every fused cluster near the box with its IoU and score, plus each member's box at
that location, so A and B can be told apart without guessing.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

ROOT = Path(r"E:\X光")
RUN = ROOT / "runs" / "audit" / "ensemble" / "20261201_152153_F-B-H1-D-G-S2-SOUP"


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
    ap.add_argument("--img", type=int, required=True)
    ap.add_argument("--class", dest="cls", default="drinkbottle")
    ap.add_argument("--box", required=True, help="x,y,w,h")
    args = ap.parse_args()
    box = [float(v) for v in args.box.split(",")]

    fused = json.loads((RUN / "preds_fused_iou55.json").read_text(encoding="utf-8"))
    singles = {f.stem.replace("preds_single_", ""):
               json.loads(f.read_text(encoding="utf-8"))
               for f in sorted(RUN.glob("preds_single_*.json"))}

    near = [p for p in fused if p["image_id"] == args.img
            and p["category_id"] == args.cls and iou(box, p["bbox"]) > 0.25]
    near.sort(key=lambda p: -p["score"])
    print(f"GT box {box} in image {args.img} class {args.cls}")
    print(f"fused clusters with IoU>0.25: {len(near)}")
    print(f"{'score':>10}{'IoU':>8}   fused xywh")
    for p in near:
        print(f"{p['score']:>10.5f}{iou(box, p['bbox']):>8.3f}   "
              f"{[round(v,1) for v in p['bbox']]}")

    print("\nper-model boxes near the ground truth (IoU>0.5):")
    print(f"{'model':<7}{'score':>9}{'IoU':>7}   xywh")
    for m, plist in singles.items():
        cand = [p for p in plist if p["image_id"] == args.img
                and p["category_id"] == args.cls and iou(box, p["bbox"]) > 0.5]
        if not cand:
            print(f"{m:<7}{'-':>9}{'-':>7}   (none)")
            continue
        best = max(cand, key=lambda p: p["score"])
        print(f"{m:<7}{best['score']:>9.4f}{iou(box, best['bbox']):>7.3f}   "
              f"{[round(v,1) for v in best['bbox']]}")

    # how many models would form a mutually consistent cluster around the truth?
    boxes = []
    for m, plist in singles.items():
        cand = [p for p in plist if p["image_id"] == args.img
                and p["category_id"] == args.cls and iou(box, p["bbox"]) > 0.5]
        if cand:
            boxes.append(max(cand, key=lambda p: p["score"]))
    if boxes:
        agree = collections.Counter()
        for i, a in enumerate(boxes):
            for b in boxes:
                if a is not b and iou(a["bbox"], b["bbox"]) >= 0.55:
                    agree[i] += 1
        print(f"\nmodels whose boxes mutually agree at IoU>=0.55 (per box): "
              f"{sorted(agree.values(), reverse=True)}")
        print("  -> if these are 0 or 1, every model forms its own singleton cluster and the "
              "score rule divides each by the model count")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
