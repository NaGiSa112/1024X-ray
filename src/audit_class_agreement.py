"""Find label errors as disagreements between annotations and a strong model (GPU).

    python src/audit_class_agreement.py --weights runs/first_test/S3_semi_round2/weights/best_map50.pt

What it looks for.  The geometry audit found only 5 defects in 13,464 boxes, so the labels
are geometrically clean; if labels are wrong it must be SEMANTICALLY -- a box whose class
contradicts what the object actually is.  That is exactly the inconsistency that would
cap knife/tool/drinkbottle performance and cannot be fixed by more data or bigger models.

Method: run a strong model over the TRAINING images, match each ground-truth box to the
best overlapping prediction, and report the cases where

    IoU(gt, pred) >= 0.5   (the model found the object)   AND
    pred.class != gt.class  (but called it something else) AND
    pred.conf  >= threshold

A high-confidence different-class match on a well-localised box is the signature of a
mislabelled annotation, not of a model failure: the model agrees where the object is, so
the localisation is right and only the class arbitration differs.  Cases where nothing
overlaps (IoU < 0.5) are NOT label errors -- they are the invisibility problem already
quantified by mine_hard_examples.py.

Nothing is deleted here.  The earlier deletion experiment (conflicted duplicates removed,
equal epochs, same 489-image split) cost -2.22 mAP, so the output is a ranked review list:
per class, how many training boxes the model would relabel, which is a direct measure of
label inconsistency for that class.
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

ROOT = Path(r"E:\X光")
IMG = ROOT / "data" / "yolo" / "images" / "train"
LBL = ROOT / "data" / "yolo" / "labels" / "train"
OUT = ROOT / "runs" / "audit" / "class_agreement"
CLASSES = ["drinkbottle", "glassbottle", "knife", "laptop",
           "metalbottle", "pressuretank", "tool", "umbrella"]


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
    ap.add_argument("--weights", default=str(ROOT / "runs/first_test/S3_semi_round2/weights/best_map50.pt"))
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--match-iou", type=float, default=0.5)
    ap.add_argument("--report-conf", type=float, default=0.5,
                    help="only report a disagreement when the model is at least this confident")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    from ultralytics import YOLO

    files = sorted(IMG.glob("*.jpg"))
    if args.limit:
        files = files[: args.limit]
    print(f"train images {len(files)}   model {Path(args.weights).name} @{args.imgsz}")

    model = YOLO(args.weights)
    names = list(model.names.values()) if isinstance(model.names, dict) else list(model.names)
    if set(names) != set(CLASSES):
        print(f"  warning: model classes differ from ours: {names}")

    OUT.mkdir(parents=True, exist_ok=True)
    total_gt = collections.Counter()
    matched = collections.Counter()
    agree = collections.Counter()
    disagree = collections.defaultdict(list)      # gt_class -> [records]
    confusion = collections.Counter()             # (gt, pred) -> count

    for start in range(0, len(files), 8):
        chunk = files[start: start + 8]
        with contextlib.redirect_stdout(io.StringIO()):
            results = model.predict([str(p) for p in chunk], imgsz=args.imgsz,
                                    conf=args.conf, iou=0.7, max_det=300,
                                    verbose=False, device=0)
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
                b = r.boxes.xyxy.cpu().numpy().astype(np.float32)
                s = r.boxes.conf.cpu().numpy()
                c = r.boxes.cls.cpu().numpy().astype(int)
                for box, sc, ci in zip(b, s, c):
                    preds.append((names[int(ci)], box, float(sc)))
            if not preds:
                for cname, _ in gts:
                    total_gt[cname] += 1
                continue
            pboxes = np.asarray([pb for _, pb, _ in preds])
            for cname, gbox in gts:
                total_gt[cname] += 1
                ious = iou_matrix(gbox[None, :], pboxes)[0]
                j = int(ious.argmax())
                if ious[j] < args.match_iou:
                    continue
                matched[cname] += 1
                pname, _, pconf = preds[j]
                if pname == cname:
                    agree[cname] += 1
                else:
                    confusion[(cname, pname)] += 1
                    if pconf >= args.report_conf:
                        disagree[cname].append({
                            "image": p.stem, "iou": round(float(ious[j]), 3),
                            "conf": round(pconf, 3), "pred": pname,
                            "gt_box_size": [round(float(gbox[2] - gbox[0])),
                                            round(float(gbox[3] - gbox[1]))],
                        })
        if start % (8 * 60) == 0:
            print(f"  {start + len(chunk)}/{len(files)}", flush=True)

    print(f"\n{'class':<14}{'gt':>7}{'matched':>9}{'agree':>7}{'disagree':>10}{'inconsistency':>15}")
    summary = {}
    for c in CLASSES:
        if not total_gt[c]:
            continue
        inc = (matched[c] - agree[c]) / matched[c] * 100 if matched[c] else 0.0
        summary[c] = {"gt": total_gt[c], "matched": matched[c], "agree": agree[c],
                      "disagree": matched[c] - agree[c], "inconsistency_pct": round(inc, 1)}
        print(f"{c:<14}{total_gt[c]:>7}{matched[c]:>9}{agree[c]:>7}"
              f"{matched[c]-agree[c]:>10}{inc:>14.1f}%")

    print("\ntop confusions (gt -> predicted):")
    for (g, pr), n in confusion.most_common(10):
        print(f"  {g:<14} -> {pr:<14} {n}")

    (OUT / "class_agreement.json").write_text(json.dumps(
        {"summary": summary,
         "confusions": {f"{g}->{pr}": n for (g, pr), n in confusion.most_common()},
         "examples": {c: sorted(v, key=lambda x: -x["conf"])[:40]
                      for c, v in disagree.items()}},
        indent=2), encoding="utf-8")
    print(f"\n-> {OUT / 'class_agreement.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
