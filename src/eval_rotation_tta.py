"""Test rotation test-time augmentation: predict on 0/90/180/270 degrees and fuse.

    python src/eval_rotation_tta.py --weights weights/soup_S1S3T1.pt
    python src/eval_rotation_tta.py --weights weights/soup_S1S3T1.pt --imgsz 1280

Why rotation is a real candidate here and not just another knob.  The existing TTA only flips and
rescales; it never rotates.  But in a baggage X-ray the same object appears at any orientation, and
the detector was trained with fliplr/flipud only, so its output is not rotation-equivariant.  Rotating
the INPUT by 90/180/270 and mapping the boxes back is exact for axis-aligned boxes (a 90-degree
rotation maps a rectangle to a rectangle), so the fused prediction sees four genuinely different
views of the same object rather than four noisy copies.

Fusion is weighted box fusion with one vote per rotation, identical in spirit to the multi-model
fusion, so the comparison against the plain single-view score isolates the augmentation effect.

Reported per class as well as overall, because the mechanism predicts a class-dependent effect:
elongated objects (knife, umbrella) should benefit most from seeing four orientations.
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
GT = ROOT / "runs" / "audit" / "ensemble" / "20261201_152153_F-B-H1-D-G-S2-SOUP" / "gt.json"
DENSE = ROOT / "runs" / "audit" / "gt_dense_489.json"
VAL = ROOT / "data" / "yolo_night75b" / "images" / "val"
OUT = ROOT / "runs" / "audit" / "rot_tta"


def rot_boxes(boxes: np.ndarray, W: float, H: float, k: int) -> np.ndarray:
    """Rotate xyxy boxes by k*90 degrees, returning xyxy in the rotated image frame.

    k=1: rotate the image 90 degrees counter-clockwise, so the new size is (H, W).
    """
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    if k == 0:
        return boxes
    if k == 1:      # (x, y) -> (y, W - x)
        return np.stack([y1, W - x2, y2, W - x1], axis=1)
    if k == 2:      # (x, y) -> (W - x, H - y)
        return np.stack([W - x2, H - y2, W - x1, H - y1], axis=1)
    if k == 3:      # (x, y) -> (H - y, x)
        return np.stack([H - y2, x1, H - y1, x2], axis=1)
    raise ValueError(k)


def inv_boxes(boxes: np.ndarray, W: float, H: float, k: int) -> np.ndarray:
    """Map boxes from the k-rotated frame back to the original frame."""
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    if k == 0:
        return boxes
    if k == 1:      # inverse of (x,y)->(y, W-x): (x', y') -> (W - y', x')
        return np.stack([W - y2, x1, W - y1, x2], axis=1)
    if k == 2:
        return np.stack([W - x2, H - y2, W - x1, H - y1], axis=1)
    if k == 3:      # inverse of (x,y)->(H-y, x): (x',y') -> (y', H - x')
        return np.stack([y1, H - x2, y2, H - x1], axis=1)
    raise ValueError(k)


def iou_one(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax1, ay1, ax2, ay2 = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    bx1, by1, bx2, by2 = b[0], b[1], b[2], b[3]
    ix1, iy1 = np.maximum(ax1, bx1), np.maximum(ay1, by1)
    ix2, iy2 = np.minimum(ax2, bx2), np.minimum(ay2, by2)
    iw, ih = np.maximum(0, ix2 - ix1), np.maximum(0, iy2 - iy1)
    inter = iw * ih
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return np.where(ua > 0, inter / ua, 0.0)


def wbf(views: list[dict], iou_thr: float) -> list[dict]:
    """views: [{'boxes': (N,4) xyxy, 'scores': (N,), 'cls': (N,)}] -> fused xyxyscorecls."""
    allb, alls, allc, allv = [], [], [], []
    for vi, v in enumerate(views):
        for k in range(len(v["boxes"])):
            allb.append(v["boxes"][k]); alls.append(v["scores"][k])
            allc.append(v["cls"][k]); allv.append(vi)
    if not allb:
        return []
    allb = np.asarray(allb, np.float32)
    alls = np.asarray(alls, np.float32)
    out = []
    # fuse per class, one vote per view
    for c in np.unique(allc):
        idx = np.where(np.asarray(allc) == c)[0]
        order = idx[np.argsort(-alls[idx])]
        used = np.zeros(len(alls), bool)
        for i in order:
            if used[i]:
                continue
            ious = iou_one(allb, allb[i])
            members = np.where((ious >= iou_thr) & (~used))[0]
            seen, keep = set(), []
            for j in members:
                if allv[j] in seen:
                    continue
                seen.add(allv[j]); keep.append(int(j))
            if not keep:
                continue
            used[keep] = True
            kk = np.asarray(keep, np.int64)
            w = alls[kk]
            box = (allb[kk] * w[:, None]).sum(0) / max(w.sum(), 1e-9)
            score = float(w.mean() * len(seen) / len(views))
            out.append({"box": box, "score": score, "cls": int(c)})
    return out


def ap_all(gt: dict, preds: list[dict], tag: str) -> dict[str, float]:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with tempfile.TemporaryDirectory() as td:
        g = Path(td) / "g.json"; p = Path(td) / "p.json"
        g.write_text(json.dumps(gt), encoding="utf-8")
        p.write_text(json.dumps(preds), encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            cg = COCO(str(g)); cd = cg.loadRes(str(p))
            ev = COCOeval(cg, cd, "bbox"); ev.params.iouThrs = np.array([0.5])
            ev.evaluate(); ev.accumulate()
    prec = ev.eval["precision"]
    out = {}
    for k, c in enumerate(CLASSES):
        arr = prec[0, :, k, 0, 2]; arr = arr[arr > -1]
        out[c] = float(np.mean(arr)) if arr.size else float("nan")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--rotations", default="0,1,2,3")
    ap.add_argument("--iou-thr", type=float, default=0.55)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO
    gt = json.loads(GT.read_text(encoding="utf-8"))
    dense = json.loads(DENSE.read_text(encoding="utf-8")) if DENSE.is_file() else None
    files = {im["id"]: VAL / im["file_name"] for im in gt["images"]}
    rots = [int(x) for x in args.rotations.split(",")]

    model = YOLO(args.weights)
    names = list(model.names.values()) if isinstance(model.names, dict) else list(model.names)

    fused = []
    single_view_scores = {}
    ids = sorted(files)
    for s in range(0, len(ids), 6):
        chunk = ids[s: s + 6]
        views_per_img = {i: [] for i in chunk}
        for k in rots:
            tiles = []
            with contextlib.redirect_stdout(io.StringIO()):
                for img_id in chunk:
                    from PIL import Image
                    with Image.open(files[img_id]) as im:
                        im = im.convert("RGB")
                        W, H = im.size
                        if k:
                            im = im.rotate(90 * k, expand=True)
                        # PIL decodes to RGB, but ultralytics treats numpy input as BGR (OpenCV
                        # convention).  Feeding RGB silently swaps the material colours that carry
                        # most of the signal in an X-ray, which collapses AP -- the first control
                        # run scored 0.157 for exactly this reason.
                        arr = np.asarray(im)[:, :, ::-1].copy()
                    tiles.append((img_id, arr, W, H))
                res = model.predict([t[1] for t in tiles], imgsz=args.imgsz, conf=0.001,
                                    iou=0.7, max_det=300, augment=True, verbose=False, device=0)
            for (img_id, arr, W, H), r in zip(tiles, res):
                if r.boxes is None or len(r.boxes) == 0:
                    continue
                b = r.boxes.xyxy.cpu().numpy().astype(np.float32)
                sc = r.boxes.conf.cpu().numpy().astype(np.float32)
                cl = r.boxes.cls.cpu().numpy().astype(np.int64)
                back = inv_boxes(b, W, H, k)
                views_per_img[img_id].append({"boxes": back, "scores": sc, "cls": np.array(
                    [CLASSES.index(names[int(x)]) if names[int(x)] in CLASSES else 0 for x in cl])})
        for img_id, views in views_per_img.items():
            if not views:
                continue
            for f in wbf(views, args.iou_thr):
                fused.append({"image_id": img_id, "category_id": CLASSES[f["cls"]],
                              "bbox": [float(f["box"][0]), float(f["box"][1]),
                                       float(f["box"][2] - f["box"][0]),
                                       float(f["box"][3] - f["box"][1])],
                              "score": f["score"]})

    a = ap_all(gt, fused, "rot")
    d = ap_all(dense, fused, "rotdense") if dense else None
    m = float(np.nanmean([a[c] for c in CLASSES]))
    md = float(np.nanmean([d[c] for c in CLASSES])) if d else float("nan")
    print(f"\nrotation TTA ({','.join(map(str, rots))}) @{args.imgsz} x iou {args.iou_thr}")
    print(f"{'class':<14}{'AP orig':>10}")
    for c in CLASSES:
        print(f"{c:<14}{a[c]:>10.4f}")
    print(f"{'8-class':<14}{m:>10.4f}    dense8 {md:.4f}")
    (OUT / f"rot_{Path(args.weights).stem}_{args.imgsz}.json").write_text(json.dumps(
        {"weights": str(args.weights), "imgsz": args.imgsz, "rotations": rots,
         "orig": a, "mean_orig": m, "mean_dense": md}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
