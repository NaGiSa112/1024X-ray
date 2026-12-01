"""Find the training images where the current model fails, per class.

    python src/mine_hard_examples.py --weights runs/first_test/S3_semi_round2/weights/best_map50.pt
    python src/mine_hard_examples.py --weights ... --class drinkbottle --imgsz 1280

Why: the ensemble misses 60 of 148 drinkbottle instances on the validation split while
misclassifying only 2 -- those are objects it never finds, not objects it confuses.
Knowing WHICH training images contain that failure pattern is the only way to act on it
(oversample them, or inspect what makes them invisible).

Method: run the model on the TRAINING images, match predictions to ground truth at
IoU 0.5, and record every ground-truth box that no prediction covers well.  The output
is per-class lists of (image, box, best IoU achieved), so a human can review the worst
cases instead of guessing.

This is deliberately a single-model measurement: the 2026-11-25 lesson was that
selecting among configurations on a small split does not transfer, so the point here is
diagnosis, not model selection.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

CLASSES = ["drinkbottle", "glassbottle", "knife", "laptop",
           "metalbottle", "pressuretank", "tool", "umbrella"]
ROOT = Path(r"E:\X光")
IMG = ROOT / "data" / "yolo" / "images" / "train"
LBL = ROOT / "data" / "yolo" / "labels" / "train"
OUT = ROOT / "runs" / "audit" / "hard_examples"


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)), dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + bb[None, :] - inter, 1e-9)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.05,
                    help="low threshold: we want near-misses counted as found")
    ap.add_argument("--cls", default="", help="restrict to one class")
    ap.add_argument("--limit", type=int, default=0, help="0 = all training images")
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    from ultralytics import YOLO

    files = sorted(IMG.glob("*.jpg"))
    if args.limit:
        files = files[: args.limit]
    print(f"training images {len(files)}   weights {args.weights}   imgsz {args.imgsz}")

    model = YOLO(args.weights)
    names = list(model.names.values()) if isinstance(model.names, dict) else list(model.names)
    canon = {n: n for n in CLASSES}
    label_of = {}
    for n in names:
        label_of[n] = n if n in canon else None

    missed = collections.defaultdict(list)
    total_gt = collections.Counter()
    total_found = collections.Counter()

    for start in range(0, len(files), args.batch):
        chunk = files[start: start + args.batch]
        with contextlib.redirect_stdout(io.StringIO()):
            results = model.predict([str(p) for p in chunk], imgsz=args.imgsz,
                                    conf=args.conf, iou=0.7, max_det=300, verbose=False)
        for p, r in zip(chunk, results):
            lbl = LBL / f"{p.stem}.txt"
            if not lbl.exists():
                continue
            with Image.open(p) as im:
                W, H = im.size
            gts = []
            for line in lbl.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                q = line.split()
                c = CLASSES[int(float(q[0]))]
                cx, cy, bw, bh = map(float, q[1:5])
                gts.append((c, np.array([(cx - bw / 2) * W, (cy - bh / 2) * H,
                                         (cx + bw / 2) * W, (cy + bh / 2) * H],
                                        dtype=np.float32)))
            if not gts:
                continue
            preds = []
            if r.boxes is not None and len(r.boxes):
                b = r.boxes.xyxy.cpu().numpy()
                s = r.boxes.conf.cpu().numpy()
                cl = r.boxes.cls.cpu().numpy().astype(int)
                for box, sc, ci in zip(b, s, cl):
                    preds.append((names[ci], box.astype(np.float32), float(sc)))
            for cname, gbox in gts:
                total_gt[cname] += 1
                cand = [pb for (pn, pb, ps) in preds if pn == cname]
                best = 0.0
                if cand:
                    ious = iou_matrix(gbox[None, :], np.asarray(cand))
                    best = float(ious.max())
                if best >= 0.5:
                    total_found[cname] += 1
                else:
                    missed[cname].append({"image": p.stem, "iou": round(best, 3),
                                          "box": [round(float(v), 1) for v in gbox],
                                          "size": [round(float(gbox[2] - gbox[0]), 1),
                                                   round(float(gbox[3] - gbox[1]), 1)]})
        if start % (args.batch * 50) == 0:
            print(f"  {start + len(chunk)}/{len(files)}", flush=True)

    print(f"\n{'class':<14}{'gt':>7}{'found':>7}{'missed':>7}{'miss rate':>11}")
    for c in CLASSES:
        if total_gt[c] == 0:
            continue
        mr = 1 - total_found[c] / total_gt[c]
        print(f"{c:<14}{total_gt[c]:>7}{total_found[c]:>7}"
              f"{total_gt[c]-total_found[c]:>7}{mr*100:>10.1f}%")

    OUT.mkdir(parents=True, exist_ok=True)
    payload = {c: sorted(v, key=lambda x: x["iou"]) for c, v in missed.items()}
    (OUT / "missed.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\nworst cases per class (lowest achieved IoU):")
    for c in CLASSES:
        if c not in missed or not missed[c]:
            continue
        n = len(missed[c])
        print(f"\n  {c}  ({n} missed)")
        for rec in sorted(missed[c], key=lambda x: x["iou"])[:6]:
            print(f"    {rec['image']}  bestIoU {rec['iou']:.3f}  box {rec['size'][0]:.0f}x{rec['size'][1]:.0f}px")
    print(f"\n-> {OUT / 'missed.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
