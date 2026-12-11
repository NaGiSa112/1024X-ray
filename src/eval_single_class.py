"""Score a single-class specialist against the same 489-image split, for one class only.

    python src/eval_single_class.py --class drinkbottle --weights runs/first_test/SC_drink/weights/best_map50.pt
    python src/eval_single_class.py --class pressuretank --weights ... --imgsz 1280

Why a separate evaluator.  The eight-class evaluator assumes eight categories in the ground truth and
reads the AP of one column; here the model emits exactly one class and the ground truth must be
filtered to that class as well, otherwise the comparison is not like-for-like.

Both protocols are reported, matching the project's v2 convention:

    orig  the untouched 489-image labels
    dense the same labels plus the high-confidence unmatched boxes that densification treats as
          missing annotation

The point of the exercise: if a dedicated one-class detector scores far above the 0.650 that the
eight-class fusion achieves on drinkbottle, class competition is the cause and a per-class
specialist ensemble is worth building.  If it also plateaus near 0.65-0.75, the labels are the
ceiling and no modelling work can recover it.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(r"E:\X光")
CLASSES = ["drinkbottle", "glassbottle", "knife", "laptop",
           "metalbottle", "pressuretank", "tool", "umbrella"]
ORIG_GT = ROOT / "runs" / "audit" / "ensemble" / "20261201_152153_F-B-H1-D-G-S2-SOUP" / "gt.json"
DENSE_GT = ROOT / "runs" / "audit" / "gt_dense_489.json"
VAL_IMG = ROOT / "data" / "yolo_night75b" / "images" / "val"


def ap_one(gt: dict, preds: list[dict], cls: str, tag: str) -> float:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    cats = [{"id": cls, "name": cls}]
    imgs = gt["images"]
    anns = [a for a in gt["annotations"] if a["category_id"] == cls]
    with tempfile.TemporaryDirectory() as td:
        g = Path(td) / "g.json"
        p = Path(td) / "p.json"
        g.write_text(json.dumps({"images": imgs, "annotations": anns, "categories": cats}),
                     encoding="utf-8")
        if not preds:
            return 0.0
        p.write_text(json.dumps(preds), encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            cg = COCO(str(g))
            cd = cg.loadRes(str(p))
            ev = COCOeval(cg, cd, "bbox")
            ev.params.iouThrs = np.array([0.5])
            ev.evaluate()
            ev.accumulate()
    arr = ev.eval["precision"][0, :, 0, 0, 2]
    arr = arr[arr > -1]
    return float(np.mean(arr)) if arr.size else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--class", dest="cls", required=True, choices=CLASSES)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    from ultralytics import YOLO

    orig = json.loads(ORIG_GT.read_text(encoding="utf-8"))
    dense = json.loads(DENSE_GT.read_text(encoding="utf-8")) if DENSE_GT.is_file() else None
    files = {im["id"]: VAL_IMG / im["file_name"] for im in orig["images"]}

    model = YOLO(args.weights)
    names = list(model.names.values()) if isinstance(model.names, dict) else list(model.names)
    if len(names) != 1:
        print(f"WARNING: model has {len(names)} classes, expected 1 ({names})")

    ids = sorted(files)
    preds = []
    for s in range(0, len(ids), 8):
        chunk = ids[s: s + 8]
        with contextlib.redirect_stdout(io.StringIO()):
            res = model.predict([str(files[i]) for i in chunk], imgsz=args.imgsz, conf=0.001,
                                iou=0.7, max_det=300, augment=True, verbose=False, device=0)
        for img_id, r in zip(chunk, res):
            if r.boxes is None or len(r.boxes) == 0:
                continue
            b = r.boxes.xyxy.cpu().numpy()
            sc = r.boxes.conf.cpu().numpy()
            for box, score in zip(b, sc):
                preds.append({"image_id": img_id, "category_id": args.cls,
                              "bbox": [float(box[0]), float(box[1]),
                                       float(box[2] - box[0]), float(box[3] - box[1])],
                              "score": float(score)})

    a = ap_one(orig, preds, args.cls, "orig")
    d = ap_one(dense, preds, args.cls, "dense") if dense else float("nan")
    tag = args.tag or Path(args.weights).parent.parent.name
    print(f"\n{args.cls} specialist ({tag}) @{args.imgsz}+TTA")
    print(f"  orig  AP@0.5 = {a:.4f}")
    print(f"  dense AP@0.5 = {d:.4f}")
    print(f"  reference: 8-class fusion on this class = 0.650 (orig) / 0.7677 (dense)")
    print(f"  reference: best 8-class single model    = 0.5987 (orig, S3d)")
    out = ROOT / "runs" / "audit" / "single_class"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.cls}_{tag}_{args.imgsz}.json").write_text(json.dumps(
        {"class": args.cls, "tag": tag, "imgsz": args.imgsz, "orig": a, "dense": d,
         "predictions": len(preds)}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
