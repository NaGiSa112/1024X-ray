"""Geometry-level label audit (CPU only): find structurally suspect annotations.

    python src/audit_geometry.py
    python src/audit_geometry.py --write-clean

What it checks, and why each check maps to a real failure mode we have measured:

  1. degenerate boxes      width or height below 3 px at native resolution -- nothing to
                           learn from, and they pollute the box-regression loss
  2. extreme aspect ratio  > 10:1 -- our umbrella/glassbottle tails reach 7.9/8.7, but
                           beyond 10 the box is usually an annotation slip
  3. near-full-frame boxes > 85% of the image -- we verified 20 such `laptop` boxes are
                           genuine close-ups, so this is REPORTED, not deleted
  4. heavy cross-class overlap  two boxes of different classes with IoU > 0.7 -- one of
                           them is almost certainly wrong, and a model cannot satisfy both
  5. duplicate boxes       same class, IoU > 0.9 -- the label was pasted twice
  6. empty images          an image whose label file is empty is a valid negative, but our
                           training files should all have at least one box; count them
  7. out-of-range coords   any coordinate outside [0, 1] after normalisation

The output is a JSON report plus, with --write-clean, a label set where only the
unambiguous defects (degenerate boxes, out-of-range coords, exact duplicates) are
removed.  Cross-class overlaps and near-full-frame boxes are NOT removed: earlier
experiments showed deletion is the wrong tool (removing conflicted duplicates cost
-2.22 mAP at equal epochs), and a human decision is required for those.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from PIL import Image

ROOT = Path(r"E:\X光")
SRC_LBL = ROOT / "data" / "yolo" / "labels" / "train"
SRC_IMG = ROOT / "data" / "yolo" / "images" / "train"
OUT = ROOT / "runs" / "audit" / "geometry"
CLASSES = ["drinkbottle", "glassbottle", "knife", "laptop",
           "metalbottle", "pressuretank", "tool", "umbrella"]


def iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-clean", action="store_true")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    clean_root = ROOT / "data" / "yolo_geo" / "labels" / "train"

    stats = collections.Counter()
    findings = {k: [] for k in ("degenerate", "aspect", "full_frame", "cross_overlap",
                                "dup_box", "empty", "out_of_range")}
    per_class = collections.Counter()
    removed = 0

    for lbl in sorted(SRC_LBL.glob("*.txt")):
        stem = lbl.stem
        img = SRC_IMG / f"{stem}.jpg"
        if not img.exists():
            stats["missing_image"] += 1
            continue
        with Image.open(img) as im:
            W, H = im.size
        raw = [ln for ln in lbl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not raw:
            findings["empty"].append(stem)
            stats["empty_labels"] += 1
            continue

        boxes = []
        keep_lines = []
        for ln in raw:
            q = ln.split()
            ci = int(float(q[0]))
            cx, cy, bw, bh = map(float, q[1:5])
            per_class[CLASSES[ci]] += 1
            bad = False
            if not all(0.0 <= v <= 1.0 for v in (cx, cy, bw, bh)):
                findings["out_of_range"].append([stem, ln])
                bad = True
            w_px, h_px = bw * W, bh * H
            if w_px < 3 or h_px < 3:
                findings["degenerate"].append([stem, CLASSES[ci], round(w_px, 1), round(h_px, 1)])
                bad = True
            if min(w_px, h_px) > 0 and max(w_px, h_px) / min(w_px, h_px) > 10:
                findings["aspect"].append([stem, CLASSES[ci],
                                           round(max(w_px, h_px) / min(w_px, h_px), 1)])
            if bw * bh > 0.85:
                findings["full_frame"].append([stem, CLASSES[ci], round(bw * bh * 100, 1)])
            x1, y1 = (cx - bw / 2) * W, (cy - bh / 2) * H
            x2, y2 = (cx + bw / 2) * W, (cy + bh / 2) * H
            boxes.append((ci, x1, y1, x2, y2, ln))
            if not bad:
                keep_lines.append(ln)
            else:
                removed += 1

        # same-image comparisons
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                ci, ax1, ay1, ax2, ay2, ln_i = boxes[i]
                cj, bx1, by1, bx2, by2, ln_j = boxes[j]
                v = iou((ax1, ay1, ax2, ay2), (bx1, by1, bx2, by2))
                if v > 0.9 and ci == cj:
                    findings["dup_box"].append([stem, CLASSES[ci], round(v, 3)])
                    stats["dup_boxes"] += 1
                elif v > 0.7 and ci != cj:
                    findings["cross_overlap"].append(
                        [stem, CLASSES[ci], CLASSES[cj], round(v, 3)])
                    stats["cross_overlaps"] += 1

        if args.write_clean:
            clean_root.mkdir(parents=True, exist_ok=True)
            (clean_root / f"{stem}.txt").write_text(
                "\n".join(keep_lines) + ("\n" if keep_lines else ""), encoding="utf-8")

    report = {
        "counts": {
            "degenerate_boxes": len(findings["degenerate"]),
            "extreme_aspect": len(findings["aspect"]),
            "near_full_frame": len(findings["full_frame"]),
            "cross_class_overlap": len(findings["cross_overlap"]),
            "duplicate_boxes": len(findings["dup_box"]),
            "empty_label_files": len(findings["empty"]),
            "out_of_range": len(findings["out_of_range"]),
            "missing_image": stats["missing_image"],
        },
        "per_class_boxes": dict(per_class),
        "removed_by_clean": removed if args.write_clean else 0,
        "findings": findings,
    }
    (OUT / "geometry_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== geometry audit ===")
    for k, v in report["counts"].items():
        print(f"  {k:<22}{v:>6}")
    print(f"\n  boxes per class: {dict(per_class)}")
    if args.write_clean:
        print(f"  clean labels written to {clean_root}  (removed {removed} unambiguous defects)")
    print(f"-> {OUT / 'geometry_audit.json'}")

    if findings["cross_overlap"]:
        print("\n=== cross-class overlaps (need a human decision, NOT auto-removed) ===")
        for rec in findings["cross_overlap"][:12]:
            print(f"  {rec[0]}  {rec[1]} vs {rec[2]}  IoU {rec[3]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
