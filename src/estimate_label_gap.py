"""Estimate how much of a class's low AP is caused by missing annotations rather than model error.

    python src/estimate_label_gap.py

Why.  For drinkbottle, 30% of predictions above 0.5 confidence overlap NO ground-truth box of any
class (not even a 0.3 IoU near-miss), and the crops look like ordinary plastic bottles.  If those
objects are simply unlabelled, then the measured AP is depressed by the annotation, not by the
model, and every optimisation aimed at drinkbottle is fighting a ceiling that the metric imposes.

This quantifies that ceiling in a deliberately crude way: take the high-confidence unmatched
predictions, ADD them to the ground truth, and recompute AP.

    This is circular by construction and is NOT a score.  It is an upper bound: it assumes every
    unmatched high-confidence box is a missing label.  Its value is the SIZE of the jump -- if
    drinkbottle goes 0.65 -> 0.85 when the gaps are filled, then at most ~0.20 of its AP is model
    error and the rest is annotation.  A small jump would mean the opposite.

Reported per class, because three classes (drinkbottle, pressuretank, glassbottle) show apparent
gaps while the others (laptop 0%, tool 0%, umbrella 3%) do not.  That split decides which classes
are worth optimising against this metric at all.
"""

from __future__ import annotations

import collections
import contextlib
import io
import json
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(r"E:\X光")
RUN = ROOT / "runs" / "audit" / "ensemble" / "20261201_152153_F-B-H1-D-G-S2-SOUP"
CLASSES = ["drinkbottle", "glassbottle", "knife", "laptop",
           "metalbottle", "pressuretank", "tool", "umbrella"]
CONF = 0.5
NEAR = 0.3


def iou(a, b) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax1 + aw, bx1 + bw), min(ay1 + ah, by1 + bh)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def ap_per_class(gt_obj: dict, preds_list: list[dict]) -> dict[str, float]:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with tempfile.TemporaryDirectory() as td:
        g = Path(td) / "g.json"
        p = Path(td) / "p.json"
        g.write_text(json.dumps(gt_obj), encoding="utf-8")
        p.write_text(json.dumps(preds_list), encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            cg = COCO(str(g))
            cd = cg.loadRes(str(p))
            ev = COCOeval(cg, cd, "bbox")
            ev.params.iouThrs = np.array([0.5])
            ev.evaluate()
            ev.accumulate()
    per = {}
    for k, c in enumerate(CLASSES):
        arr = ev.eval["precision"][0, :, k, 0, 2]
        arr = arr[arr > -1]
        per[c] = float(np.mean(arr)) if arr.size else float("nan")
    return per


def main() -> int:
    gt = json.loads((RUN / "gt.json").read_text(encoding="utf-8"))
    preds = json.loads((RUN / "preds_fused_iou55.json").read_text(encoding="utf-8"))
    gt_by = collections.defaultdict(list)
    for a in gt["annotations"]:
        gt_by[a["image_id"]].append(a)

    base = ap_per_class(gt, preds)

    extra = []
    aid = 900000
    per_class_extra = collections.Counter()
    for p in preds:
        if p["score"] < CONF:
            continue
        best = max((iou(p["bbox"], a["bbox"]) for a in gt_by.get(p["image_id"], [])), default=0.0)
        if best >= NEAR:
            continue
        aid += 1
        x, y, w, h = p["bbox"]
        extra.append({"id": aid, "image_id": p["image_id"],
                      "category_id": p["category_id"], "bbox": [x, y, w, h],
                      "area": w * h, "iscrowd": 0})
        per_class_extra[p["category_id"]] += 1

    gt2 = {"images": gt["images"], "categories": gt["categories"],
           "annotations": gt["annotations"] + extra}
    upper = ap_per_class(gt2, preds)

    print(f"unmatched boxes with conf >= {CONF} added as pseudo-GT: {len(extra)}")
    print(f"\n{'class':<14}{'GT boxes':>9}{'added':>7}{'AP measured':>13}{'AP upper':>10}{'jump':>8}")
    for c in CLASSES:
        n_gt = sum(1 for a in gt["annotations"] if a["category_id"] == c)
        print(f"{c:<14}{n_gt:>9}{per_class_extra[c]:>7}{base[c]:>13.4f}{upper[c]:>10.4f}"
              f"{upper[c]-base[c]:>+8.4f}")
    m1 = float(np.nanmean([base[c] for c in CLASSES]))
    m2 = float(np.nanmean([upper[c] for c in CLASSES]))
    print(f"{'8-class mean':<14}{'':>9}{'':>7}{m1:>13.4f}{m2:>10.4f}{m2-m1:>+8.4f}")
    print("\nInterpretation: a large jump means the class is annotation-limited (the metric caps it),")
    print("so local optimisation there is fighting the labels, not the model.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
