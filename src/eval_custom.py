"""Score any fine-tuned checkpoint on our 8 classes, with the fork patch applied.

    python src/eval_custom.py --weights runs/first_test/X_DOAM/weights/best.pt
    python src/eval_custom.py --weights ... --imgsz 1024,1280

Why a separate evaluator: checkpoints from the jgen fork contain modules (DOAM, LIM_DFPN,
UpsampleAdd, NextViT) that only exist after `extract_fork_modules.build_patcher()` runs,
so a plain ultralytics val call fails.  This script patches first, then evaluates.

Scoring is done with pycocotools on our own val labels at IoU 0.5 with per-class means,
matching every other number in this project so results stay comparable.  Class ids come
from our data.yaml (already 8 classes after fine-tuning), and the name list is read from
the model so a mismatch is reported instead of silently scoring zeros.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(r"E:\X光")
sys.path.insert(0, str(ROOT / "src"))

CLASSES = ["drinkbottle", "glassbottle", "knife", "laptop",
           "metalbottle", "pressuretank", "tool", "umbrella"]
OUT = ROOT / "runs" / "audit" / "hetero_eval"


def build_gt():
    from PIL import Image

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
    return gt_path, files, len(anns)


def score(gt_path: Path, preds: list[dict], tag: str) -> dict:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", default="1024,1280")
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--tag", default="")
    ap.add_argument("--tta", action="store_true",
                    help="test-time augmentation, matching the protocol of the 0.8160 S3 figure")
    args = ap.parse_args()

    import extract_fork_modules as E
    E.build_patcher()

    from ultralytics import YOLO

    wpath = Path(args.weights)
    if not wpath.is_absolute():
        wpath = ROOT / wpath
    if not wpath.is_file():
        print(f"missing weights {wpath}")
        return 1

    gt_path, files, n_ann = build_gt()
    model = YOLO(str(wpath))
    names = list(model.names.values()) if isinstance(model.names, dict) else list(model.names)
    unknown = [n for n in names if n not in CLASSES]
    print(f"val {len(files)} images, {n_ann} gt boxes; model classes {len(names)}"
          + (f"; UNMATCHED {unknown}" if unknown else "; all names match"))

    tag = args.tag or wpath.parent.parent.name
    results = []
    for sz in [int(s) for s in args.imgsz.split(",")]:
        preds = []
        for start in range(0, len(files), 8):
            chunk = files[start: start + 8]
            with contextlib.redirect_stdout(io.StringIO()):
                res = model.predict([str(p) for p in chunk], imgsz=sz, conf=args.conf,
                                    iou=0.7, max_det=300, augment=args.tta,
                                    verbose=False, device=0)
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
            print(f"  @{sz}: no predictions")
            continue
        s = score(gt_path, preds, f"{tag}_{sz}")
        pc = s["per_class"]
        results.append({"model": tag, "imgsz": sz, "mAP50": s["overall"], "per_class": pc})
        print(f"  {tag} @{sz:<5} mAP50 {s['overall']:.4f}  drink {pc['drinkbottle']:.4f}  "
              f"tool {pc['tool']:.4f}  knife {pc['knife']:.4f}  glass {pc['glassbottle']:.4f}  "
              f"ptank {pc['pressuretank']:.4f}")

    if results:
        acc_path = OUT / "custom_singles.json"
        existing = []
        if acc_path.is_file():
            try:
                existing = json.loads(acc_path.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                existing = []
        existing = [r for r in existing if r["model"] != tag] + results
        acc_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        print(f"-> {acc_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
