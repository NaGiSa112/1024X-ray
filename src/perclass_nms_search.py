"""Per-class NMS IoU search on cached fused predictions -- GPU/CUDA-free, torchvision-accelerated.

    python src/perclass_nms_search.py --run SOUP

Why.  Diagnosis of the weakest classes showed the boxes are already found and well placed
(drinkbottle: 95.3% of ground truths correctly classified, mean IoU 0.869) while AP sits at
0.652.  The cause is duplicate detections: the fused output emits 2.22 boxes per drinkbottle
ground truth and ~50 predictions per true box overall, because weighted box fusion with a
single global IoU of 0.55 does not collapse near-duplicates coming from seven members.  Each
surviving duplicate counts as a false positive, and AP is a ranking metric, so precision dies.

Two properties make this search cheap and safe:

  * AP for one class depends only on that class's own predictions, so the merge threshold can
    be optimised per class independently: 8 separate 1-D searches, not an 8-D grid.
  * the predictions are cached, so no model runs at all; only merging and pycocotools rescoring.

Speed note: greedy NMS in pure Python is O(n^2) and hung on the 14k glassbottle boxes, so this
uses torchvision.ops.nms (C++/CUDA kernels, CPU tensors here) instead.

Overfitting is a real risk with 12-150 boxes per class, so the chosen per-class thresholds must
be validated by a fold-wise paired comparison before anything is exported.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path

import numpy as np
import torch
from torchvision.ops import nms as tv_nms

ROOT = Path(r"E:\X光")
CLASSES = ["drinkbottle", "glassbottle", "knife", "laptop",
           "metalbottle", "pressuretank", "tool", "umbrella"]
RUNS = {
    "v3(S3)": "20261122_114415_F-B-H1-D-G-S2-S3",
    "SOUP": "20261201_152153_F-B-H1-D-G-S2-SOUP",
}
OUT = ROOT / "runs" / "audit" / "perclass_nms"


def merge_class(preds: list[dict], iou_thr: float) -> list[dict]:
    """Greedy NMS over one class's predictions (already the only class in the list)."""
    if not preds:
        return []
    if iou_thr >= 1.0:
        return list(preds)
    order = sorted(range(len(preds)), key=lambda i: -preds[i]["score"])
    boxes = torch.tensor([preds[i]["bbox"] for i in order], dtype=torch.float32)
    # xywh -> xyxy for torchvision
    xyxy = torch.stack([boxes[:, 0], boxes[:, 1],
                        boxes[:, 0] + boxes[:, 2], boxes[:, 1] + boxes[:, 3]], dim=1)
    scores = torch.tensor([preds[i]["score"] for i in order], dtype=torch.float32)
    keep = tv_nms(xyxy, scores, float(iou_thr)).tolist()
    return [preds[order[k]] for k in keep]


def ap_one_class(gt: dict, preds_c: list[dict], cls: str, tag: str) -> float:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    g = OUT / f"_g_{tag}.json"
    p = OUT / f"_p_{tag}.json"
    g.write_text(json.dumps({"images": gt["images"], "annotations": gt["annotations"],
                             "categories": gt["categories"]}), encoding="utf-8")
    p.write_text(json.dumps(preds_c) if preds_c else "[]", encoding="utf-8")
    if not preds_c:
        g.unlink(missing_ok=True)
        return 0.0
    with contextlib.redirect_stdout(io.StringIO()):
        cg = COCO(str(g))
        cd = cg.loadRes(str(p))
        ev = COCOeval(cg, cd, "bbox")
        ev.params.iouThrs = np.array([0.5])
        ev.evaluate()
        ev.accumulate()
    arr = ev.eval["precision"][0, :, CLASSES.index(cls), 0, 2]
    arr = arr[arr > -1]
    g.unlink(missing_ok=True)
    p.unlink(missing_ok=True)
    return float(np.mean(arr)) if arr.size else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="SOUP")
    ap.add_argument("--thresholds", default="0.15,0.25,0.35,0.45,0.55,0.65,0.75,0.85")
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    thresholds = [float(x) for x in args.thresholds.split(",")]

    run_dir = ROOT / "runs" / "audit" / "ensemble" / RUNS[args.run]
    gt = json.loads((run_dir / "gt.json").read_text(encoding="utf-8"))
    preds = json.loads((run_dir / "preds_fused_iou55.json").read_text(encoding="utf-8"))

    by_class: dict[str, list[dict]] = {c: [] for c in CLASSES}
    for p in preds:
        if p["category_id"] in by_class:
            by_class[p["category_id"]].append(p)

    # fold assignment for the paired validation
    ids = sorted(im["id"] for im in gt["images"])
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(ids))
    fold_of = {ids[perm[i]]: i % args.folds for i in range(len(ids))}

    print(f"{'class':<14}{'boxes':>8}{'AP@0.55':>10}{'best iou':>10}{'AP best':>10}"
          f"{'delta':>8}{'kept':>7}{'fold-sig':>10}")
    chosen, rows = {}, []
    for c in CLASSES:
        plist = by_class[c]
        if not plist:
            continue
        base = ap_one_class(gt, plist, c, f"base_{c}")
        best = (base, 0.55, len(plist))
        for thr in thresholds:
            merged = merge_class(plist, thr)
            s = ap_one_class(gt, merged, c, f"{c}_{thr}")
            if not np.isnan(s) and s > best[0] + 1e-9:
                best = (s, thr, len(merged))
        chosen[c] = best[1]

        # paired fold check on the chosen threshold vs no extra merging
        d = []
        for f in range(args.folds):
            gi = {im["id"] for im in gt["images"] if fold_of[im["id"]] == f}
            gt_f = {"images": [im for im in gt["images"] if im["id"] in gi],
                    "annotations": [a for a in gt["annotations"] if a["image_id"] in gi],
                    "categories": gt["categories"]}
            a0 = ap_one_class(gt_f, [p for p in plist if p["image_id"] in gi], c, f"{c}_b{f}")
            a1 = ap_one_class(gt_f, [p for p in merge_class(plist, best[1])
                                     if p["image_id"] in gi], c, f"{c}_m{f}")
            if not (np.isnan(a0) or np.isnan(a1)):
                d.append(a1 - a0)
        sig = "n/a"
        if len(d) >= 3:
            m, sd = float(np.mean(d)), float(np.std(d, ddof=1))
            sig = "yes" if abs(m) > 2 * sd else "no"
        print(f"{c:<14}{len(plist):>8}{base:>10.4f}{best[1]:>10.2f}{best[0]:>10.4f}"
              f"{best[0]-base:>+8.4f}{best[2]:>7}{sig:>10}")
        rows.append({"class": c, "boxes": len(plist), "ap_base": base,
                     "iou": best[1], "ap_best": best[0], "fold_sig": sig})

    base_scores = [r["ap_base"] for r in rows]
    best_scores = [r["ap_best"] for r in rows]
    print(f"\n8-class mean: {np.mean(base_scores):.4f} -> {np.mean(best_scores):.4f} "
          f"({np.mean(best_scores)-np.mean(base_scores):+.4f})")
    print(f"chosen: {chosen}")
    (OUT / "perclass_nms.json").write_text(json.dumps(
        {"run": args.run, "chosen": chosen, "rows": rows,
         "mean_base": float(np.mean(base_scores)),
         "mean_best": float(np.mean(best_scores))}, indent=2), encoding="utf-8")
    print(f"-> {OUT / 'perclass_nms.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
