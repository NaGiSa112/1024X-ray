"""Check whether a low fused score is caused by averaging (dilution) or by all members agreeing low.

    python src/check_score_dilution.py

Why.  The weakest class (drinkbottle, AP 0.652) has ~19% of its ground truths matched by a
`drinkbottle` prediction with IoU above 0.8 yet a fused score near 0.0001.  A correct box with a
vanishing score is only possible in two ways, and the fix differs completely:

  * DILUTION -- some member is confident but weighted box fusion averages its score with several
    near-zero members, so a 0.7 vote becomes 0.05.  Fix: fuse scores with max, or with a
    confidence-weighted rule instead of the mean.
  * AGREEMENT -- every member is genuinely unconfident (e.g. crowded bag, unusual bottle).
    Fix: training data or capacity, not fusion.

This prints, for the same ground-truth boxes, the fused score beside each member's score, so the
cause is read off directly instead of inferred.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(r"E:\X光")
RUN = ROOT / "runs" / "audit" / "ensemble" / "20261201_152153_F-B-H1-D-G-S2-SOUP"


def iou(a, b) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax1 + aw, bx1 + bw), min(ay1 + ah, by1 + bh)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def main() -> int:
    gt = json.loads((RUN / "gt.json").read_text(encoding="utf-8"))
    fused = json.loads((RUN / "preds_fused_iou55.json").read_text(encoding="utf-8"))
    singles = {}
    for f in sorted(RUN.glob("preds_single_*.json")):
        singles[f.stem.replace("preds_single_", "")] = json.loads(f.read_text(encoding="utf-8"))
    models = list(singles)

    # every drinkbottle GT, with its fused score and each member's score at the same place
    rows = []
    for a in gt["annotations"]:
        if a["category_id"] != "drinkbottle":
            continue
        img, box = a["image_id"], a["bbox"]
        fp = [p for p in fused if p["image_id"] == img and p["category_id"] == "drinkbottle"]
        if not fp:
            continue
        best = max(fp, key=lambda p: iou(box, p["bbox"]))
        if iou(box, best["bbox"]) < 0.5:
            continue
        per = {}
        for m in models:
            cand = [p for p in singles[m]
                    if p["image_id"] == img and p["category_id"] == "drinkbottle"]
            per[m] = max((p["score"] for p in cand
                          if iou(box, p["bbox"]) >= 0.5), default=0.0)
        rows.append({"img": img, "fused": best["score"], "per": per,
                     "max": max(per.values()) if per else 0.0,
                     "mean": sum(per.values()) / max(1, len(per))})

    low = [r for r in rows if r["fused"] < 0.05]
    print(f"drinkbottle GT matched with IoU>=0.5: {len(rows)}")
    print(f"  of which fused score < 0.05      : {len(low)}")
    print()
    hdr = f"{'img':>5}{'fused':>9}{'max':>8}{'mean':>8}  " + "".join(f"{m:>7}" for m in models)
    print(hdr)
    for r in low[:12]:
        line = f"{r['img']:>5}{r['fused']:>9.4f}{r['max']:>8.3f}{r['mean']:>8.3f}  "
        line += "".join(f"{r['per'].get(m, 0):>7.3f}" for m in models)
        print(line)

    if low:
        dil = [r for r in low if r["max"] > 0.30 and r["fused"] < r["max"] / 3]
        print()
        print(f"cases where some member was confident (max>0.30) but fusion reported <1/3 of it: "
              f"{len(dil)}/{len(low)}")
        print(f"  -> if this number is large the fusion score rule is the problem")
        print(f"mean fused {sum(r['fused'] for r in low)/len(low):.4f}  "
              f"mean max {sum(r['max'] for r in low)/len(low):.4f}  "
              f"mean mean {sum(r['mean'] for r in low)/len(low):.4f}")
        # what would AP look like if the fused score were replaced by the member max?
        for mode in ("max", "mean"):
            scores = {id(r): r[mode] for r in rows}
            print(f"  (score rule '{mode}' would give these boxes "
                  f"{sum(1 for r in low if scores[id(r)] > 0.3)}/{len(low)} above 0.3)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
