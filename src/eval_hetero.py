"""Evaluate the five heterogeneous EDS-1 models as single models.

    python src/eval_hetero.py
    python src/eval_hetero.py --only HR,DOAM --imgsz 1024,1280

Why these five.  The 2026-11-30 overnight run established the two conditions a fusion
member needs, from two opposite results:

  H1 (HGNetV2 backbone, EDS-1 pretrained)  single 0.7566  -> contributed +1.15
  YOLO11l (C3k2/C2PSA, COCO pretrained)    single 0.7455  -> contributed -1.15

The difference is domain pretraining, not architecture novelty.  These five models have
BOTH: each replaces part of the network (neck, attention, or backbone) while keeping the
EDS-1 X-ray pretraining:

  HR              UpsampleAdd high-resolution neck
  LIM             LIM_DFPN lightweight inner-outer neck
  DOAM            de-occlusion attention module (designed for overlapping baggage)
  NextViT-YOLOv8  NextViT transformer backbone
  NextViT-RTDETR  NextViT backbone with an RT-DETR head

Single-model scores are measured first and on their own, because they are free of the
selection bias that made the greedy ensemble search look good locally (+1.34) and worse
online (-0.26).

Each model reports its own class names; the mapping to our 8 competition classes goes
through the class NAME, never the index (an early bug in this project reversed classes
silently).
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

ROOT = Path(r"E:\X光")
sys.path.insert(0, str(ROOT / "src"))

CLASSES = ["drinkbottle", "glassbottle", "knife", "laptop",
           "metalbottle", "pressuretank", "tool", "umbrella"]
CANDIDATES = {
    "HR": "hr_eds1.pt",
    "LIM": "lim_eds1.pt",
    "DOAM": "doam_eds1.pt",
    "NextYOLO": "nextvit_yolov8_eds1.pt",
    "NextRTDETR": "nextvit_rtdetr.pt",
}
OUT = ROOT / "runs" / "audit" / "hetero_eval"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma list, default all five")
    ap.add_argument("--imgsz", default="1024,1280")
    ap.add_argument("--data", default=str(ROOT / "data" / "yolo_night75b" / "data.yaml"))
    ap.add_argument("--conf", type=float, default=0.001)
    args = ap.parse_args()

    import numpy as np
    from PIL import Image

    import extract_fork_modules as E
    E.build_patcher()          # makes the fork's custom modules importable

    from ultralytics import YOLO
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    keys = ([k.strip() for k in args.only.split(",") if k.strip()]
            or list(CANDIDATES))
    sizes = [int(s) for s in args.imgsz.split(",")]

    # ---- build GT from our own val labels (never trust the model's own val) ----
    val_img = ROOT / "data" / "yolo_night75b" / "images" / "val"
    val_lbl = ROOT / "data" / "yolo_night75b" / "labels" / "val"
    files = sorted(val_img.glob("*.jpg"))
    images, anns, ann_id = [], [], 1
    for img_id, p in enumerate(files, start=1):
        with Image.open(p) as im:
            W, H = im.size
        images.append({"id": img_id, "file_name": p.name, "width": W, "height": H})
        lbl = val_lbl / f"{p.stem}.txt"
        if not lbl.exists():
            continue
        for line in lbl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            q = line.split()
            c = CLASSES[int(float(q[0]))]
            cx, cy, bw, bh = map(float, q[1:5])
            w, h = bw * W, bh * H
            anns.append({"id": ann_id, "image_id": img_id, "category_id": c,
                         "bbox": [(cx - bw / 2) * W, (cy - bh / 2) * H, w, h],
                         "area": w * h, "iscrowd": 0})
            ann_id += 1
    OUT.mkdir(parents=True, exist_ok=True)
    gt_path = OUT / "gt.json"
    gt_path.write_text(json.dumps({"images": images, "annotations": anns,
                                   "categories": [{"id": c, "name": c} for c in CLASSES]}),
                       encoding="utf-8")
    print(f"val images {len(files)}  gt boxes {len(anns)}")

    def score(preds: list[dict], tag: str) -> dict:
        tmp = OUT / f"tmp_{tag}.json"
        tmp.write_text(json.dumps(preds), encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            gt = COCO(str(gt_path))
            dt = gt.loadRes(str(tmp))
            ev = COCOeval(gt, dt, "bbox")
            ev.params.iouThrs = np.array([0.5])
            ev.evaluate()
            ev.accumulate()
        prec = ev.eval["precision"]
        per = {}
        for k, name in enumerate(CLASSES):
            arr = prec[0, :, k, 0, 2]
            arr = arr[arr > -1]
            per[name] = float(np.mean(arr)) if arr.size else float("nan")
        tmp.unlink(missing_ok=True)
        return {"overall": float(np.nanmean(list(per.values()))), "per_class": per}

    rows = []
    for key in keys:
        wpath = ROOT / "weights" / CANDIDATES[key]
        if not wpath.is_file():
            print(f"  {key}: weight missing")
            continue
        model = YOLO(str(wpath))
        names = list(model.names.values()) if isinstance(model.names, dict) else list(model.names)
        unknown = [n for n in names if n not in CLASSES]
        if unknown:
            print(f"  {key}: {len(unknown)} class names not in our 8: {unknown[:6]}")
        for sz in sizes:
            preds = []
            for start in range(0, len(files), 8):
                chunk = files[start: start + 8]
                with contextlib.redirect_stdout(io.StringIO()):
                    with contextlib.suppress(Exception):
                        res = model.predict([str(p) for p in chunk], imgsz=sz,
                                            conf=args.conf, iou=0.7, max_det=300,
                                            verbose=False, device=0)
                    res = locals().get("res")
                if not res:
                    continue
                for off, r in enumerate(res):
                    if r.boxes is None or len(r.boxes) == 0:
                        continue
                    b = r.boxes.xyxy.cpu().numpy()
                    s = r.boxes.conf.cpu().numpy()
                    c = r.boxes.cls.cpu().numpy().astype(int)
                    for box, sc, ci in zip(b, s, c):
                        name = names[int(ci)]
                        if name not in CLASSES:
                            continue
                        preds.append({"image_id": start + off + 1, "category_id": name,
                                      "bbox": [float(box[0]), float(box[1]),
                                               float(box[2] - box[0]), float(box[3] - box[1])],
                                      "score": float(sc)})
            if not preds:
                print(f"  {key} @{sz}: no predictions")
                continue
            s = score(preds, f"{key}_{sz}")
            pc = s["per_class"]
            rows.append({"model": key, "imgsz": sz, "mAP50": s["overall"],
                         "per_class": pc, "boxes": len(preds)})
            print(f"  {key:<12} @{sz:<5} mAP50 {s['overall']:.4f}  "
                  f"drink {pc['drinkbottle']:.4f}  tool {pc['tool']:.4f}  "
                  f"knife {pc['knife']:.4f}  ({len(preds)} boxes)")

    if rows:
        (OUT / "hetero_singles.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print("\n=== ranked ===")
        for r in sorted(rows, key=lambda x: -x["mAP50"]):
            print(f"  {r['model']:<12} @{r['imgsz']:<5} {r['mAP50']:.4f}")
        print("  reference: S3 0.8160 | B 0.8007 | F 0.7873 | H1 0.7566 | YOLO11l 0.7455")
        print(f"\n-> {OUT / 'hetero_singles.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
