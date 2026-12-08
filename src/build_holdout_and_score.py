"""Build a reserved holdout from the 489-image dev set and rescore every prediction file on it.

    python src/build_holdout_and_score.py
    python src/build_holdout_and_score.py --size 100 --seed 0

Why this exists (the four reviewers' P0).  The 489 images served simultaneously as the
early-stopping metric for training, the member-selection set, the WBF threshold search, the
per-member resolution search, the soup recipe search and the per-class resolution search.
Every reported local score is therefore a maximum taken over that same data.

This script does two things:

1. Splits the 489 into a RESERVED holdout and a development remainder, stratified by the
   rarest class present in each image so the rare classes are not accidentally emptied
   (the previous even/odd split gave one half a single `tool` box, which made the
   "both halves improved" check meaningless).

2. Rescores every stored prediction file on three sets: full 489, development remainder,
   and the reserved holdout -- reporting both the 8-class mean and the 7-class mean with
   `tool` excluded, because tool carries 12 boxes in total and single-handedly decides
   ~1 point of the headline number.

Honest caveat that is printed in the output: the holdout was already touched by past
selections, so it is not a historically clean test set.  It becomes clean only from this
point forward.  Treat its numbers as the best available estimate, not as an unbiased one.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path

import numpy as np

ROOT = Path(r"E:\X光")
CLASSES = ["drinkbottle", "glassbottle", "knife", "laptop",
           "metalbottle", "pressuretank", "tool", "umbrella"]
RARITY = ["tool", "laptop", "knife", "pressuretank", "umbrella",
          "metalbottle", "drinkbottle", "glassbottle"]
RUNS = {
    "v3   (S3 in)": "20261122_114415_F-B-H1-D-G-S2-S3",
    "SOUP (soup in)": "20261201_152153_F-B-H1-D-G-S2-SOUP",
}
OUT = ROOT / "runs" / "audit" / "holdout"


def load_gt(run_dir: Path) -> dict:
    return json.loads((run_dir / "gt.json").read_text(encoding="utf-8"))


def split(gt: dict, size: int, seed: int):
    """Stratified-by-rarest-class split; returns (holdout_ids, dev_ids)."""
    per_image = collections.defaultdict(collections.Counter)
    for a in gt["annotations"]:
        per_image[a["image_id"]][a["category_id"]] += 1
    ids = [im["id"] for im in gt["images"]]
    rng = random.Random(seed)

    strata: dict[str, list[int]] = collections.defaultdict(list)
    for i in ids:
        counts = per_image.get(i, {})
        rarity_hit = next((c for c in RARITY if counts.get(c, 0) > 0), "glassbottle")
        strata[rarity_hit].append(i)
    for v in strata.values():
        rng.shuffle(v)

    frac = size / len(ids)
    holdout: list[int] = []
    for cls in RARITY:
        pool = strata.get(cls, [])
        if not pool:
            continue
        # at least one image per class that only appears rarely, so the class is measured
        take = max(1, int(round(len(pool) * frac))) if len(pool) <= 60 else int(round(len(pool) * frac))
        holdout.extend(pool[:take])
    holdout = sorted(set(holdout))[:size]
    dev = sorted(set(ids) - set(holdout))
    return holdout, dev, per_image


def score(gt: dict, preds: list[dict], ids: set[int], tag: str) -> dict:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    import contextlib
    import io

    images = [im for im in gt["images"] if im["id"] in ids]
    anns = [a for a in gt["annotations"] if a["image_id"] in ids]
    gt_path = OUT / f"_gt_{tag}.json"
    gt_path.write_text(json.dumps({"images": images, "annotations": anns,
                                   "categories": gt["categories"]}), encoding="utf-8")
    pr = [p for p in preds if p["image_id"] in ids]
    if not pr:
        return {"overall": float("nan"), "overall_no_tool": float("nan"), "per_class": {}}
    pred_path = OUT / f"_pred_{tag}.json"
    pred_path.write_text(json.dumps(pr), encoding="utf-8")
    with contextlib.redirect_stdout(io.StringIO()):
        cg = COCO(str(gt_path))
        cd = cg.loadRes(str(pred_path))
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
    gt_path.unlink(missing_ok=True)
    pred_path.unlink(missing_ok=True)
    vals = [v for v in per.values() if not np.isnan(v)]
    no_tool = [v for k, v in per.items() if k != "tool" and not np.isnan(v)]
    return {"overall": float(np.mean(vals)) if vals else float("nan"),
            "overall_no_tool": float(np.mean(no_tool)) if no_tool else float("nan"),
            "per_class": per}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    run = ROOT / "runs" / "audit" / "ensemble" / RUNS["v3   (S3 in)"]
    gt = load_gt(run)

    holdout, dev, per_image = split(gt, args.size, args.seed)
    print(f"split: holdout {len(holdout)} images, dev {len(dev)} images (seed {args.seed})")

    # report per-class box counts so it is visible what is actually measurable
    def counts(ids):
        c = collections.Counter()
        for a in gt["annotations"]:
            if a["image_id"] in ids:
                c[a["category_id"]] += 1
        return c

    ch, cd_ = counts(set(holdout)), counts(set(dev))
    print(f"\n{'class':<14}{'holdout boxes':>14}{'dev boxes':>11}")
    for c in CLASSES:
        print(f"{c:<14}{ch[c]:>14}{cd_[c]:>11}")

    # score every stored prediction file on all three sets
    rows = []
    for label, dname in RUNS.items():
        d = ROOT / "runs" / "audit" / "ensemble" / dname
        for pf in sorted(d.glob("preds_*.json")):
            preds = json.loads(pf.read_text(encoding="utf-8"))
            for setname, ids in (("full489", set(im["id"] for im in gt["images"])),
                                 ("dev", set(dev)), ("holdout", set(holdout))):
                s = score(gt, preds, ids, f"{dname[:8]}_{pf.stem}_{setname}")
                rows.append({"config": label, "preds": pf.stem, "set": setname,
                             "mAP50": s["overall"], "mAP50_no_tool": s["overall_no_tool"],
                             "per_class": s["per_class"]})

    print(f"\n=== scores (8-class mean / 7-class mean excluding tool) ===")
    print(f"{'config':<16}{'preds':<26}{'holdout':>18}{'dev':>18}{'full489':>18}")
    for label, dname in RUNS.items():
        for pf_name in sorted({r["preds"] for r in rows if r["config"] == label}):
            cells = []
            for setname in ("holdout", "dev", "full489"):
                r = next((x for x in rows if x["config"] == label
                          and x["preds"] == pf_name and x["set"] == setname), None)
                cells.append(f"{r['mAP50']:.4f}/{r['mAP50_no_tool']:.4f}" if r else "-")
            print(f"{label:<16}{pf_name:<26}" + "".join(f"{c:>18}" for c in cells))

    (OUT / "holdout_report.json").write_text(json.dumps(
        {"seed": args.seed, "size": args.size,
         "holdout_ids": holdout, "dev_ids": dev,
         "holdout_class_boxes": {c: ch[c] for c in CLASSES},
         "dev_class_boxes": {c: cd_[c] for c in CLASSES},
         "scores": rows,
         "caveat": "holdout was already touched by past selections; clean only from now on"},
        indent=2), encoding="utf-8")
    print(f"\n-> {OUT / 'holdout_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
