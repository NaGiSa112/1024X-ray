"""Fuse with per-class member weights derived from each member's own per-class AP.

    python src/fuse_classweighted.py
    python src/fuse_classweighted.py --iou 0.5,0.55 --alpha 0.0,0.5,1.0,2.0

Why.  Today's other inference-side attempts all failed or hurt: per-class NMS merging (+0.0005),
dual-scale voting (-0.94), swapping in the tool-annotated model (-1.0), souping it (-1.4).  One
mechanism remains untested: the fusion gives every member an equal say even in a class where it
is weak.  The score rule is an unweighted mean over the members that agreed, so a member with
drinkbottle AP 0.45 drags the fused score down exactly as much as one with AP 0.80.

Fix: weight each member's vote by its own AP in that class,

    weight_{m,c} = (AP_{m,c} / mean_m AP_{m,c}) ** alpha

with alpha = 0 reproducing the current unweighted fusion exactly -- a built-in control that must
land on 0.8590 at iou 0.55, otherwise the re-implementation is wrong and no other row counts.

Honest prior: this is a selection-flavoured adjustment (150 boxes for the weakest class), so a
gain only means something if it clears the ~0.8 point paired threshold.

All weights come from the cached per-member predictions; the whole study is CPU only.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path

import numpy as np

ROOT = Path(r"E:\X光")
CLASSES = ["drinkbottle", "glassbottle", "knife", "laptop",
           "metalbottle", "pressuretank", "tool", "umbrella"]
CACHE = ROOT / "runs" / "audit" / "pred_cache"
GT_PATH = ROOT / "runs" / "audit" / "ensemble" / "20261122_114415_F-B-H1-D-G-S2-S3" / "gt.json"
OUT = ROOT / "runs" / "audit" / "classweight_fuse"

SOURCES = {
    "F": "F_1280_489.json", "B": "B_1280_489.json", "H1": "H1_1024_489.json",
    "D": "D_1024_489.json", "G": "G_1024_489.json", "S2": "S2_1280_489.json",
    "SOUP": "SOUP_1280_489.json",
}


def load(name: str) -> dict[tuple[int, str], np.ndarray, np.ndarray]:
    """-> {(image_id, class): (boxes Nx4 xywh, scores N)} using 1-based image ids."""
    data = json.loads((CACHE / name).read_text(encoding="utf-8"))
    raw: dict[tuple[int, str], list] = {}
    for img_id, recs in data.items():
        iid = int(img_id) + 1          # cache is 0-based, gt.json is 1-based
        for ci, score, box in recs:
            ci = int(ci)
            if not (0 <= ci < len(CLASSES)):
                continue
            x1, y1, x2, y2 = (float(v) for v in box)
            raw.setdefault((iid, CLASSES[ci]), []).append(
                ([x1, y1, x2 - x1, y2 - y1], float(score)))
    out = {}
    for k, v in raw.items():
        out[k] = (np.asarray([b for b, _ in v], np.float32),
                  np.asarray([s for _, s in v], np.float32))
    return out


def iou_one(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax1, ay1, aw, ah = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    bx1, by1, bw, bh = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    ix1, iy1 = np.maximum(ax1, bx1), np.maximum(ay1, by1)
    ix2, iy2 = np.minimum(ax1 + aw, bx1 + bw), np.minimum(ay1 + ah, by1 + bh)
    iw, ih = np.maximum(0, ix2 - ix1), np.maximum(0, iy2 - iy1)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return np.where(union > 0, inter / union, 0.0)


def ap_class(gt: dict, preds: list[dict], cls: str, tag: str) -> float:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    g = OUT / f"_g_{tag}.json"
    p = OUT / f"_p_{tag}.json"
    g.write_text(json.dumps({"images": gt["images"], "annotations": gt["annotations"],
                             "categories": gt["categories"]}), encoding="utf-8")
    if not preds:
        g.unlink(missing_ok=True)
        return 0.0
    p.write_text(json.dumps(preds), encoding="utf-8")
    with contextlib.redirect_stdout(io.StringIO()):
        cg = COCO(str(g))
        cd = cg.loadRes(str(p))
        ev = COCOeval(cg, cd, "bbox")
        ev.params.iouThrs = np.array([0.5])
        ev.evaluate()
        ev.accumulate()
    arr = ev.eval["precision"][0, :, CLASSES.index(cls), 0, 2]
    arr = arr[arr > -1]
    g.unlink(missing_ok=True)
    p.unlink(missing_ok=True)
    return float(np.mean(arr)) if arr.size else float("nan")


def fuse_class(loaded: dict, img_id: int, cls: str, iou_thr: float,
               weights: dict[str, float] | None) -> list[dict]:
    """One image, one class: greedy clusters, one vote per member, weighted scores."""
    allb, raws, wts, allm = [], [], [], []
    for mi, (name, d) in enumerate(loaded.items()):
        hit = d.get((img_id, cls))
        if hit is None:
            continue
        boxes, scores = hit
        w = 1.0 if weights is None else float(weights.get(name, 1.0))
        for k in range(len(boxes)):
            allb.append(boxes[k])
            raws.append(scores[k])
            wts.append(w)
            allm.append(mi)
    if not allb:
        return []
    allb = np.asarray(allb, np.float32)
    raws = np.asarray(raws, np.float32)
    wts = np.asarray(wts, np.float32)
    allm = np.asarray(allm, np.int64)
    order = np.argsort(-(raws * wts))
    allb, raws, wts, allm = allb[order], raws[order], wts[order], allm[order]

    n_src = len(loaded)
    used = np.zeros(len(raws), bool)
    out = []
    for i in range(len(raws)):
        if used[i]:
            continue
        ious = iou_one(allb, allb[i])
        members = np.where((ious >= iou_thr) & (~used))[0]
        seen, keep = set(), []
        for j in members:
            if allm[j] in seen:
                continue
            seen.add(allm[j])
            keep.append(int(j))
        if not keep:
            continue
        used[keep] = True
        kk = np.asarray(keep, np.int64)
        wc = raws[kk] * wts[kk]
        if wc.sum() <= 0:
            wc = np.ones_like(wc)
        box = (allb[kk] * wc[:, None]).sum(0) / wc.sum()
        wr = wts[kk]
        score = float((raws[kk] * wr).sum() / wr.sum() * len(seen) / n_src)
        out.append({"bbox": box.tolist(), "score": score})
    out.sort(key=lambda d: -d["score"])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iou", default="0.55")
    ap.add_argument("--alpha", default="0.0,0.5,1.0,2.0")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    gt = json.loads(GT_PATH.read_text(encoding="utf-8"))
    loaded = {k: load(v) for k, v in SOURCES.items()}
    keys = sorted({k for d in loaded.values() for k in d})

    print("per-member per-class AP:")
    per_ap: dict[str, dict[str, float]] = {}
    for name, d in loaded.items():
        per_ap[name] = {}
        for c in CLASSES:
            preds = []
            for (iid, cc), (boxes, scores) in d.items():
                if cc != c:
                    continue
                for b, s in zip(boxes, scores):
                    preds.append({"image_id": iid, "category_id": c,
                                  "bbox": [float(v) for v in b], "score": float(s)})
            per_ap[name][c] = ap_class(gt, preds, c, f"{name}_{c}") if preds else float("nan")
        print(f"  {name:<5}" + "".join(f"{per_ap[name][c]:>8.3f}" for c in CLASSES))
    print(f"  {'':<5}" + "".join(f"{c[:7]:>8}" for c in CLASSES))

    results = []
    for alpha in [float(x) for x in args.alpha.split(",")]:
        for iou_thr in [float(x) for x in args.iou.split(",")]:
            out_preds = []
            for img_id, cls in keys:
                w = None
                if alpha > 0:
                    vals = [per_ap[m][cls] for m in loaded if not np.isnan(per_ap[m][cls])]
                    mu = float(np.mean(vals)) if vals else 0.0
                    if mu > 0:
                        w = {m: (per_ap[m][cls] / mu) ** alpha
                             for m in loaded if not np.isnan(per_ap[m][cls])}
                for f in fuse_class(loaded, img_id, cls, iou_thr, w):
                    out_preds.append({"image_id": img_id, "category_id": cls,
                                      "bbox": f["bbox"], "score": f["score"]})
            scores = {c: ap_class(gt, [p for p in out_preds if p["category_id"] == c],
                                  c, f"a{alpha}_{iou_thr}_{c}") for c in CLASSES}
            vals = [v for v in scores.values() if not np.isnan(v)]
            mean = float(np.mean(vals)) if vals else float("nan")
            print(f"\nalpha={alpha} iou={iou_thr}: mAP50 {mean:.4f}")
            print("  " + "  ".join(f"{c[:6]}={scores[c]:.3f}" for c in CLASSES))
            results.append({"alpha": alpha, "iou": iou_thr, "mAP50": mean,
                            "per_class": scores})

    best = max(results, key=lambda r: r["mAP50"])
    print(f"\nbest: alpha {best['alpha']} iou {best['iou']} -> {best['mAP50']:.4f}")
    (OUT / "classweight_fuse.json").write_text(json.dumps(
        {"per_member_ap": per_ap, "results": results}, indent=2), encoding="utf-8")
    print(f"-> {OUT / 'classweight_fuse.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
