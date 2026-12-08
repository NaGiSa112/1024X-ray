"""Evaluate a checkpoint against BOTH the original dev labels and a gap-filled version of them.

    python src/eval_dual_gt.py --weights runs/first_test/XD_dense/weights/best_map50.pt
    python src/eval_dual_gt.py --weights runs/first_test/X0_ctrl/weights/best_map50.pt --tag ctrl

Why two readouts.  The dev set inherited the training pool's annotation gaps: 30% of high-confidence
drinkbottle predictions and 26% of pressuretank predictions overlap no ground truth at all.  A model
trained on gap-filled labels will therefore detect those unlabelled objects MORE confidently, which
the original metric counts as false positives -- so the original number can go DOWN even when the
model genuinely improved.  Reporting only that number would mislead in the opposite direction from
before.

  val_orig   the untouched 489-image labels -> comparable with every earlier run
  val_dense  the same labels plus the 134 high-confidence unmatched boxes (conf>=0.5, no GT within
             0.3 IoU).  This is the "if the annotations were complete" metric.

The dense GT is built once and cached, so both models are always scored against identical ground
truth.  Neither number is "the" score; the pair is the result.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import io
import json
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(r"E:\X光")
CLASSES = ["drinkbottle", "glassbottle", "knife", "laptop",
           "metalbottle", "pressuretank", "tool", "umbrella"]
RUN = ROOT / "runs" / "audit" / "ensemble" / "20261201_152153_F-B-H1-D-G-S2-SOUP"
VAL_IMG = ROOT / "data" / "yolo_night75b" / "images" / "val"
DENSE_GT = ROOT / "runs" / "audit" / "gt_dense_489.json"


def iou(a, b) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax1 + aw, bx1 + bw), min(ay1 + ah, by1 + bh)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def build_dense_gt() -> dict:
    if DENSE_GT.is_file():
        return json.loads(DENSE_GT.read_text(encoding="utf-8"))
    gt = json.loads((RUN / "gt.json").read_text(encoding="utf-8"))
    preds = json.loads((RUN / "preds_fused_iou55.json").read_text(encoding="utf-8"))
    gt_by = collections.defaultdict(list)
    for a in gt["annotations"]:
        gt_by[a["image_id"]].append(a)
    extra, aid = [], 900000
    for p in preds:
        if p["score"] < 0.5:
            continue
        best = max((iou(p["bbox"], a["bbox"]) for a in gt_by.get(p["image_id"], [])), default=0.0)
        if best >= 0.3:
            continue
        aid += 1
        x, y, w, h = p["bbox"]
        extra.append({"id": aid, "image_id": p["image_id"], "category_id": p["category_id"],
                      "bbox": [x, y, w, h], "area": w * h, "iscrowd": 0})
    dense = {"images": gt["images"], "categories": gt["categories"],
             "annotations": gt["annotations"] + extra}
    DENSE_GT.parent.mkdir(parents=True, exist_ok=True)
    DENSE_GT.write_text(json.dumps(dense), encoding="utf-8")
    print(f"built dense GT: +{len(extra)} boxes -> {DENSE_GT}")
    return dense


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
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    from ultralytics import YOLO

    orig = json.loads((RUN / "gt.json").read_text(encoding="utf-8"))
    dense = build_dense_gt()
    files = {im["id"]: VAL_IMG / im["file_name"] for im in orig["images"]}

    model = YOLO(args.weights)
    names = list(model.names.values()) if isinstance(model.names, dict) else list(model.names)
    ids = sorted(files)
    preds = []
    for start in range(0, len(ids), 8):
        chunk = ids[start: start + 8]
        with contextlib.redirect_stdout(io.StringIO()):
            res = model.predict([str(files[i]) for i in chunk], imgsz=args.imgsz, conf=0.001,
                                iou=0.7, max_det=300, augment=True, verbose=False, device=0)
        for img_id, r in zip(chunk, res):
            if r.boxes is None or len(r.boxes) == 0:
                continue
            b = r.boxes.xyxy.cpu().numpy()
            s = r.boxes.conf.cpu().numpy()
            c = r.boxes.cls.cpu().numpy().astype(int)
            for box, sc, ci in zip(b, s, c):
                nm = names[int(ci)]
                if nm not in CLASSES:
                    continue
                preds.append({"image_id": img_id, "category_id": nm,
                              "bbox": [float(box[0]), float(box[1]),
                                       float(box[2] - box[0]), float(box[3] - box[1])],
                              "score": float(sc)})

    a = ap_per_class(orig, preds)
    b = ap_per_class(dense, preds)
    m1 = float(np.nanmean([a[c] for c in CLASSES]))
    m2 = float(np.nanmean([b[c] for c in CLASSES]))
    tag = args.tag or Path(args.weights).parent.parent.name
    print(f"\n=== {tag} @{args.imgsz}+TTA ===")
    print(f"{'class':<14}{'val_orig':>10}{'val_dense':>11}{'delta':>8}")
    for c in CLASSES:
        print(f"{c:<14}{a[c]:>10.4f}{b[c]:>11.4f}{b[c]-a[c]:>+8.4f}")
    print(f"{'8-class':<14}{m1:>10.4f}{m2:>11.4f}{m2-m1:>+8.4f}")

    out = ROOT / "runs" / "audit" / "dual_gt"
    out.mkdir(parents=True, exist_ok=True)
    rec = {"tag": tag, "imgsz": args.imgsz, "val_orig": a, "val_dense": b,
           "mean_orig": m1, "mean_dense": m2}
    path = out / f"{tag}_{args.imgsz}.json"
    path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(f"-> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
