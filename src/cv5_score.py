"""5-fold cross-validation of the stored fused predictions: the noise floor we never had.

    python src/cv5_score.py
    python src/cv5_score.py --k 5 --seed 0

Why.  The four reviews converged on one measurement fact: a single 489-image number with
12 tool boxes in it cannot resolve ~1-point differences, and every configuration was
selected on that same data.  A single 100-image holdout does not help because tool ends up
with one box.

This script scores each stored fused prediction file on 5 disjoint folds of the same 489
images and reports mean +- sd across folds, for both the 8-class mean and the 7-class mean
that excludes tool.  The sd is the noise floor: a claimed improvement smaller than roughly
2 sd is not distinguishable from fold composition.

It does not fix the deeper problem (the folds were also used for past selections); it
quantifies the irreducible measurement noise so future comparisons have a stated threshold.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import io
import json
import random
from pathlib import Path

import numpy as np

ROOT = Path(r"E:\X光")
CLASSES = ["drinkbottle", "glassbottle", "knife", "laptop",
           "metalbottle", "pressuretank", "tool", "umbrella"]
RUNS = {
    "v3(S3)": "20261122_114415_F-B-H1-D-G-S2-S3",
    "SOUP": "20261201_152153_F-B-H1-D-G-S2-SOUP",
}
OUT = ROOT / "runs" / "audit" / "cv5"


def score_fold(gt: dict, preds: list[dict], ids: set[int], tag: str) -> dict:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    images = [im for im in gt["images"] if im["id"] in ids]
    anns = [a for a in gt["annotations"] if a["image_id"] in ids]
    g = OUT / f"_g_{tag}.json"
    p = OUT / f"_p_{tag}.json"
    g.write_text(json.dumps({"images": images, "annotations": anns,
                             "categories": gt["categories"]}), encoding="utf-8")
    sub = [x for x in preds if x["image_id"] in ids]
    if not sub:
        return {"overall": float("nan"), "no_tool": float("nan"), "per_class": {}}
    p.write_text(json.dumps(sub), encoding="utf-8")
    with contextlib.redirect_stdout(io.StringIO()):
        cg = COCO(str(g))
        cd = cg.loadRes(str(p))
        ev = COCOeval(cg, cd, "bbox")
        ev.params.iouThrs = np.array([0.5])
        ev.evaluate()
        ev.accumulate()
    prec = ev.eval["precision"]
    per = {}
    for k, name in enumerate(CLASSES):
        arr = prec[0, :, k, 0, 2]
        arr = arr[arr > -1]
        per[name] = float(np.mean(arr)) if arr.size else float("nan")
    g.unlink(missing_ok=True)
    p.unlink(missing_ok=True)
    vals = [v for v in per.values() if not np.isnan(v)]
    nt = [v for kk, v in per.items() if kk != "tool" and not np.isnan(v)]
    return {"overall": float(np.mean(vals)) if vals else float("nan"),
            "no_tool": float(np.mean(nt)) if nt else float("nan"),
            "per_class": per}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    ref = ROOT / "runs" / "audit" / "ensemble" / RUNS["v3(S3)"]
    gt = json.loads((ref / "gt.json").read_text(encoding="utf-8"))
    ids = sorted(im["id"] for im in gt["images"])

    rng = random.Random(args.seed)
    shuffled = ids[:]
    rng.shuffle(shuffled)
    folds = [set(shuffled[i::args.k]) for i in range(args.k)]

    print(f"{len(ids)} images, {args.k} folds, seed {args.seed}")
    print(f"fold sizes: {[len(f) for f in folds]}")

    # fold composition matters: report tool boxes per fold, since tool is the fragile class
    tool_ids = {a["image_id"] for a in gt["annotations"] if a["category_id"] == "tool"}
    print(f"tool boxes per fold: "
          f"{[sum(1 for a in gt['annotations'] if a['category_id'] == 'tool' and a['image_id'] in f) for f in folds]}")

    rows = []
    print(f"\n{'config':<10}{'preds':<26}{'8-class mean±sd':>22}{'7-class mean±sd':>22}")
    for label, dname in RUNS.items():
        d = ROOT / "runs" / "audit" / "ensemble" / dname
        for pf in sorted(d.glob("preds_fused_*.json")):
            preds = json.loads(pf.read_text(encoding="utf-8"))
            o8, o7 = [], []
            for fi, f in enumerate(folds):
                s = score_fold(gt, preds, f, f"{dname[:8]}_{pf.stem}_{fi}")
                o8.append(s["overall"])
                o7.append(s["no_tool"])
            m8, s8 = float(np.mean(o8)), float(np.std(o8, ddof=1))
            m7, s7 = float(np.mean(o7)), float(np.std(o7, ddof=1))
            rows.append({"config": label, "preds": pf.stem,
                         "cv8_mean": m8, "cv8_sd": s8, "cv7_mean": m7, "cv7_sd": s7,
                         "fold8": o8, "fold7": o7})
            print(f"{label:<10}{pf.stem:<26}{m8:>13.4f} ± {s8:.4f}{m7:>13.4f} ± {s7:.4f}")

    # 2-sigma threshold for any future comparison
    if rows:
        worst = max(r["cv7_sd"] for r in rows)
        print(f"\nnoise floor (max sd across configs, 7-class): {worst:.4f}")
        print(f"=> a claimed improvement must exceed ~{2*worst:.3f} to be distinguishable")

    # paired difference between the two configs at the same iou threshold
    for iou in ("iou55", "iou50"):
        a = next((r for r in rows if r["config"] == "v3(S3)" and iou in r["preds"]), None)
        b = next((r for r in rows if r["config"] == "SOUP" and iou in r["preds"]), None)
        if a and b:
            d8 = [y - x for x, y in zip(a["fold8"], b["fold8"])]
            d7 = [y - x for x, y in zip(a["fold7"], b["fold7"])]
            print(f"\npaired SOUP - v3 ({iou}):")
            print(f"  8-class: {np.mean(d8):+.4f} ± {np.std(d8, ddof=1):.4f}  folds {['%+.4f' % v for v in d8]}")
            print(f"  7-class: {np.mean(d7):+.4f} ± {np.std(d7, ddof=1):.4f}  folds {['%+.4f' % v for v in d7]}")

    (OUT / "cv5.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"\n-> {OUT / 'cv5.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
