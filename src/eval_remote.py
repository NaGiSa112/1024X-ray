"""Evaluate a checkpoint on the cloud box with the SAME pycocotools protocol as the local runs.

Uploaded to /root/eval_remote.py and run there, so a cloud score is directly comparable with the
local 489-image numbers instead of relying on ultralytics' internal validator, which reports a
slightly different mAP and would make the comparison meaningless.

    /root/miniconda3/bin/python /root/eval_remote.py --weights /root/runs/X_v9e/weights/best.pt

Protocol matched to src/eval_custom.py:
  * same 489 images, same gt.json (uploaded next to this script)
  * conf 0.001, NMS IoU 0.7, max_det 300, TTA on
  * AP computed at IoU 0.5 only, per class, then unweighted mean over the 8 classes
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import tempfile
from pathlib import Path

import numpy as np

CLASSES = ["drinkbottle", "glassbottle", "knife", "laptop",
           "metalbottle", "pressuretank", "tool", "umbrella"]
VAL = Path("/root/xray/images/val")
GT = Path("/root/gt.json")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--tta", action="store_true", default=True)
    args = ap.parse_args()

    from ultralytics import YOLO
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    gt = json.loads(GT.read_text(encoding="utf-8"))
    files = {im["id"]: VAL / im["file_name"] for im in gt["images"]}
    missing = [p for p in files.values() if not p.is_file()]
    print(f"gt images: {len(files)}, missing: {len(missing)}")

    model = YOLO(args.weights)
    names = list(model.names.values()) if isinstance(model.names, dict) else list(model.names)

    ids = sorted(files)
    preds = []
    for start in range(0, len(ids), 8):
        chunk = ids[start: start + 8]
        with contextlib.redirect_stdout(io.StringIO()):
            res = model.predict([str(files[i]) for i in chunk], imgsz=args.imgsz, conf=0.001,
                                iou=0.7, max_det=300, augment=args.tta, verbose=False)
        for img_id, r in zip(chunk, res):
            if r.boxes is None or len(r.boxes) == 0:
                continue
            b = r.boxes.xyxy.cpu().numpy()
            s = r.boxes.conf.cpu().numpy()
            c = r.boxes.cls.cpu().numpy().astype(int)
            for box, sc, ci in zip(b, s, c):
                name = names[int(ci)]
                if name not in CLASSES:
                    continue
                preds.append({"image_id": img_id, "category_id": name,
                              "bbox": [float(box[0]), float(box[1]),
                                       float(box[2] - box[0]), float(box[3] - box[1])],
                              "score": float(sc)})
    print(f"predictions: {len(preds)}")

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "preds.json"
        p.write_text(json.dumps(preds), encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            cg = COCO(str(GT))
            cd = cg.loadRes(str(p))
            ev = COCOeval(cg, cd, "bbox")
            ev.params.iouThrs = np.array([0.5])
            ev.evaluate()
            ev.accumulate()
    prec = ev.eval["precision"]
    per = {}
    for k, c in enumerate(CLASSES):
        arr = prec[0, :, k, 0, 2]
        arr = arr[arr > -1]
        per[c] = float(np.mean(arr)) if arr.size else float("nan")
    vals = [v for v in per.values() if not np.isnan(v)]
    print(f"mAP50 {float(np.mean(vals)):.4f}  " +
          "  ".join(f"{c[:5]} {per[c]:.4f}" for c in CLASSES))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
