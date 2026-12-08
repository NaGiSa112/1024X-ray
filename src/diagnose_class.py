"""Diagnose why a class scores low: confusion vs recall vs localisation.

    python src/diagnose_class.py --class drinkbottle
    python src/diagnose_class.py --class pressuretank

Why this exists.  The fused ensemble sits at 0.8590 with a very uneven class profile:
glassbottle 0.916, metalbottle 0.983, laptop 0.987 but drinkbottle 0.652 and
pressuretank 0.716.  Because the metric is an unweighted mean over eight classes, each point
of drinkbottle is worth exactly as much as a point of laptop -- so the weakest class is the
cheapest place to gain.  But "low AP" has three very different causes and they need opposite
fixes:

  * CLASS CONFUSION -- the box is found but named wrong (e.g. a plastic bottle called
    glassbottle).  Fix: class-aware thresholds/NMS, or merge/split decisions, or more labels.
  * RECALL FAILURE -- no box at all at any confidence.  Fix: more capacity/resolution/aug.
  * LOCALISATION -- a box exists and the class is right, but IoU < 0.5.  Fix: box regression,
    resolution, or NMS suppression of near-duplicates.

This script separates the three by matching every ground-truth box to the best-overlapping
prediction and bucketing the outcome, then reports the confidence distribution of the true
class versus the competing class.  Input is the cached fused predictions, so it costs no GPU.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np

ROOT = Path(r"E:\X光")
CLASSES = ["drinkbottle", "glassbottle", "knife", "laptop",
           "metalbottle", "pressuretank", "tool", "umbrella"]
RUNS = {
    "v3(S3)": "20261122_114415_F-B-H1-D-G-S2-S3",
    "SOUP": "20261201_152153_F-B-H1-D-G-S2-SOUP",
}


def iou(a, b) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--class", dest="cls", default="drinkbottle")
    ap.add_argument("--run", default="SOUP")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--conf", type=float, default=0.001)
    args = ap.parse_args()

    run_dir = ROOT / "runs" / "audit" / "ensemble" / RUNS[args.run]
    gt = json.loads((run_dir / "gt.json").read_text(encoding="utf-8"))
    preds = json.loads((run_dir / "preds_fused_iou55.json").read_text(encoding="utf-8"))

    by_img = collections.defaultdict(list)
    for p in preds:
        if p["score"] >= args.conf:
            by_img[p["image_id"]].append(p)
    gt_by_img = collections.defaultdict(list)
    for a in gt["annotations"]:
        gt_by_img[a["image_id"]].append(a)

    target = args.cls
    bucket = collections.Counter()
    wrong_class = collections.Counter()
    true_conf, wrong_conf = [], []
    ious_when_right = []
    n_gt = 0

    for img_id, anns in gt_by_img.items():
        plist = by_img.get(img_id, [])
        for a in anns:
            if a["category_id"] != target:
                continue
            n_gt += 1
            best = None
            for p in plist:
                v = iou(a["bbox"], p["bbox"])
                if best is None or v > best[0]:
                    best = (v, p)
            if best is None or best[0] < args.iou:
                # is there a near-miss box of the right class (localisation failure)?
                right = [p for p in plist if p["category_id"] == target]
                near = max((iou(a["bbox"], p["bbox"]) for p in right), default=0.0)
                if near >= 0.3:
                    bucket["localisation (IoU 0.3-0.5)"] += 1
                else:
                    bucket["missed (no box)"] += 1
                if right:
                    true_conf.append(max(p["score"] for p in right))
                continue
            v, p = best
            ious_when_right.append(v)
            if p["category_id"] == target:
                bucket["correct"] += 1
                true_conf.append(p["score"])
            else:
                bucket["wrong class"] += 1
                wrong_class[p["category_id"]] += 1
                wrong_conf.append(p["score"])
                same = [x for x in plist if x["category_id"] == target]
                if same:
                    true_conf.append(max(x["score"] for x in same))

    print(f"class: {target}   run: {args.run}   GT boxes: {n_gt}")
    if n_gt == 0:
        return 0
    print(f"\n{'outcome':<34}{'count':>7}{'share':>9}")
    for k, v in bucket.most_common():
        print(f"{k:<34}{v:>7}{v/n_gt*100:>8.1f}%")

    if wrong_class:
        print(f"\nconfused with:")
        for k, v in wrong_class.most_common():
            print(f"  {k:<16}{v:>5}  ({v/n_gt*100:.1f}% of all {target} boxes)")

    if ious_when_right:
        arr = np.array(ious_when_right)
        print(f"\nIoU when correctly classified: mean {arr.mean():.3f} "
              f"p10 {np.percentile(arr,10):.3f} p90 {np.percentile(arr,90):.3f}")

    if true_conf:
        arr = np.array(true_conf)
        print(f"true-class score when present: mean {arr.mean():.3f} "
              f"p10 {np.percentile(arr,10):.3f} p50 {np.percentile(arr,50):.3f}")
    if wrong_conf:
        arr = np.array(wrong_conf)
        print(f"wrong-class score when it wins: mean {arr.mean():.3f} "
              f"p10 {np.percentile(arr,10):.3f} p90 {np.percentile(arr,90):.3f}")

    # how many of the GT boxes would survive a per-class score floor?
    for floor in (0.05, 0.10, 0.20, 0.30):
        keep = sum(1 for c in true_conf if c >= floor)
        print(f"  true-class score >= {floor:.2f}: {keep}/{len(true_conf)} "
              f"({keep/max(1,len(true_conf))*100:.0f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
