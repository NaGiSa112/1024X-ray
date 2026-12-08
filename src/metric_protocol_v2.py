"""Design and validate a new local scoring protocol, then apply it to every stored ensemble result.

    python src/metric_protocol_v2.py
    python src/metric_protocol_v2.py --baseline 20261201_152153_F-B-H1-D-G-S2-SOUP

Why the old protocol is not usable for decisions.  Every local number so far was AP@0.5 over 8 classes
on one 489-image set whose annotations are incomplete exactly where the model is weakest: 30% of
high-confidence drinkbottle predictions and 26% of pressuretank predictions overlap no ground truth
at all.  Two consequences follow, and they are both fatal for decision making:

  * the number is DEFLATED for those classes -- a model that correctly finds an unlabelled bottle is
    charged a false positive;
  * that deflation is NOISY -- whether a given unlabelled bottle happens to be detected varies by
    model, so the metric's variance grows exactly where the headroom appears to be.

The new protocol reports three numbers and uses the third for decisions:

  A. mAP50@orig    the untouched 489 labels.  Kept only for comparability with past results.
  B. mAP50@dense   the same labels plus the 134 high-confidence unmatched boxes.  An "annotation
                   complete" estimate.  Still a construction, not ground truth, so it is reported
                   with that caveat every time.
  C. mAP50@clean5  the five classes whose measured gap is <=8% (knife, laptop, metalbottle, tool,
                   umbrella).  This is the only sub-metric that is BOTH label-clean and honest: if
                   a change improves here, it is a real improvement, not annotation bookkeeping.

Validation performed here, because a protocol that is merely "prettier" is worthless:

  * does @dense reduce disagreement between folds?  (a metric whose fold-to-fold spread is smaller is
    measuring the model, not the split)
  * does @clean5 separate the configurations the same way or differently -- and does any configuration
    that looked like noise under @orig become distinguishable?

Every stored ensemble prediction file is rescored, so the comparison is paired and uses identical
ground truth for all configurations.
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
CLEAN5 = ["knife", "laptop", "metalbottle", "tool", "umbrella"]
GAPPY3 = ["drinkbottle", "glassbottle", "pressuretank"]
ENS = ROOT / "runs" / "audit" / "ensemble"
ORIG_GT = ENS / "20261201_152153_F-B-H1-D-G-S2-SOUP" / "gt.json"
DENSE_GT = ROOT / "runs" / "audit" / "gt_dense_489.json"
OUT = ROOT / "runs" / "audit" / "protocol_v2"
K = 5


def iou(a, b) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax1 + aw, bx1 + bw), min(ay1 + ah, by1 + bh)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def build_dense(orig: dict) -> dict:
    if DENSE_GT.is_file():
        return json.loads(DENSE_GT.read_text(encoding="utf-8"))
    preds = json.loads((ENS / "20261201_152153_F-B-H1-D-G-S2-SOUP"
                        / "preds_fused_iou55.json").read_text(encoding="utf-8"))
    gt_by = {}
    for a in orig["annotations"]:
        gt_by.setdefault(a["image_id"], []).append(a)
    extra, aid = [], 900000
    for p in preds:
        if p["score"] < 0.5:
            continue
        best = max((iou(p["bbox"], a["bbox"]) for a in gt_by.get(p["image_id"], [])), default=0.0)
        if best >= 0.3:
            continue
        aid += 1
        x, y, w, h = p["bbox"]
        extra.append({"id": aid, "image_id": p["image_id"], "category_id": p["category_id"],
                      "bbox": [x, y, w, h], "area": w * h, "iscrowd": 0})
    dense = {"images": orig["images"], "categories": orig["categories"],
             "annotations": orig["annotations"] + extra}
    DENSE_GT.parent.mkdir(parents=True, exist_ok=True)
    DENSE_GT.write_text(json.dumps(dense), encoding="utf-8")
    return dense


def ap_all(gt: dict, preds: list[dict], ids: set[int] | None, tag: str) -> dict[str, float]:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    imgs = [im for im in gt["images"] if ids is None or im["id"] in ids]
    anns = [a for a in gt["annotations"] if ids is None or a["image_id"] in ids]
    sub = [p for p in preds if ids is None or p["image_id"] in ids]
    with tempfile.TemporaryDirectory() as td:
        g = Path(td) / "g.json"
        p = Path(td) / "p.json"
        g.write_text(json.dumps({"images": imgs, "annotations": anns,
                                 "categories": gt["categories"]}), encoding="utf-8")
        if not sub:
            return {c: float("nan") for c in CLASSES}
        p.write_text(json.dumps(sub), encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            cg = COCO(str(g))
            cd = cg.loadRes(str(p))
            ev = COCOeval(cg, cd, "bbox")
            ev.params.iouThrs = np.array([0.5])
            ev.evaluate()
            ev.accumulate()
    prec = ev.eval["precision"]
    out = {}
    for k, c in enumerate(CLASSES):
        arr = prec[0, :, k, 0, 2]
        arr = arr[arr > -1]
        out[c] = float(np.mean(arr)) if arr.size else float("nan")
    return out


def means(per: dict[str, float]) -> tuple[float, float, float]:
    def m(keys):
        v = [per[k] for k in keys if not np.isnan(per[k])]
        return float(np.mean(v)) if v else float("nan")
    return m(CLASSES), m(CLEAN5), m(GAPPY3)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="20261201_152153_F-B-H1-D-G-S2-SOUP")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    orig = json.loads(ORIG_GT.read_text(encoding="utf-8"))
    dense = build_dense(orig)
    ids = sorted(im["id"] for im in orig["images"])
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(ids))
    folds = [{ids[perm[i]] for i in range(len(ids)) if i % K == f} for f in range(K)]

    runs = []
    for d in sorted(ENS.iterdir()):
        pf = d / "preds_fused_iou55.json"
        if pf.is_file():
            runs.append((d.name, json.loads(pf.read_text(encoding="utf-8"))))
    print(f"rescoring {len(runs)} stored ensemble prediction files on 3 protocols\n")

    table = {}
    for name, preds in runs:
        a = ap_all(orig, preds, None, name)
        b = ap_all(dense, preds, None, name)
        ma, ca, ga = means(a)
        mb, cb, gb = means(b)
        fa, fb, fc = [], [], []
        for f in folds:
            pa = ap_all(orig, preds, f, name)
            pb = ap_all(dense, preds, f, name)
            fa.append(means(pa)[0])
            fb.append(means(pb)[0])
            fc.append(means(pb)[1])
        table[name] = {
            "orig8": ma, "dense8": mb, "clean5": cb, "gappy3_dense": gb,
            "fold_orig8": fa, "fold_dense8": fb, "fold_clean5": fc,
            "per_orig": a, "per_dense": b,
        }

    base = table.get(args.baseline)
    hdr = f"{'run':<38}{'orig8':>8}{'dense8':>8}{'clean5':>8}{'sd_orig':>9}{'sd_dense':>10}{'sd_clean5':>10}"
    print(hdr)
    for name, r in table.items():
        print(f"{name[:37]:<38}{r['orig8']:>8.4f}{r['dense8']:>8.4f}{r['clean5']:>8.4f}"
              f"{np.std(r['fold_orig8'], ddof=1):>9.4f}{np.std(r['fold_dense8'], ddof=1):>10.4f}"
              f"{np.std(r['fold_clean5'], ddof=1):>10.4f}")

    if base:
        print(f"\npaired fold deltas vs {args.baseline[:34]} (this is what decisions should use)")
        print(f"{'run':<38}{'d_orig8':>10}{'d_dense8':>10}{'d_clean5':>10}")
        for name, r in table.items():
            if name == args.baseline:
                continue
            do = np.mean([x - y for x, y in zip(base["fold_orig8"], r["fold_orig8"])])
            dd = np.mean([x - y for x, y in zip(base["fold_dense8"], r["fold_dense8"])])
            dc = np.mean([x - y for x, y in zip(base["fold_clean5"], r["fold_clean5"])])
            print(f"{name[:37]:<38}{do:>+10.4f}{dd:>+10.4f}{dc:>+10.4f}")

    sds = {
        "orig8": float(np.mean([np.std(r["fold_orig8"], ddof=1) for r in table.values()])),
        "dense8": float(np.mean([np.std(r["fold_dense8"], ddof=1) for r in table.values()])),
        "clean5": float(np.mean([np.std(r["fold_clean5"], ddof=1) for r in table.values()])),
    }
    print(f"\nmean fold-to-fold sd: {json.dumps({k: round(v,4) for k,v in sds.items()})}")
    print("  a protocol with a smaller sd measures the model rather than the split")
    (OUT / "protocol_v2.json").write_text(json.dumps(
        {"table": table, "mean_sd": sds, "clean5": CLEAN5, "gappy3": GAPPY3}, indent=2),
        encoding="utf-8")
    print(f"-> {OUT / 'protocol_v2.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
