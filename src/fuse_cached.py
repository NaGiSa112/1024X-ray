"""Fuse cached per-model predictions on CPU: test multi-scale voting and source subsets cheaply.

    python src/fuse_cached.py --scales dual
    python src/fuse_cached.py --scales single --iou 0.55
    python src/fuse_cached.py --scales dual --iou 0.45,0.50,0.55,0.60

Why.  Every class is now detected almost perfectly (drinkbottle 148/150, pressuretank 45/45), so
no recall-side change can help; what separates an AP of 0.65 from 0.98 is the RANKING of true
boxes against false positives.  The median score of a drinkbottle true positive is 0.525 versus
0.927 for metalbottle, which is exactly why it loses.  Ranking can only improve at inference
time, and the one signal not yet used is that several members already have cached predictions at
BOTH 1024 and 1280: today each member votes once, at a single chosen resolution.

This tool therefore fuses directly from the cached per-model prediction files, which makes the
experiment pure CPU work (seconds per configuration instead of minutes of GPU), and applies the
same weighted-box-fusion rule as the production path:

  * clusters are formed greedily by descending score
  * at most ONE box per source votes in a cluster (standard WBF)
  * coordinates are score-weighted, score = mean of voter scores times the fraction of sources
    that agreed

`--scales dual` counts each (model, resolution) pair as a separate source, so a member becomes
two voters when a cache exists at both sizes.  A gain here is real test-time information, not a
selection artifact, but it still gets validated fold-wise before being trusted.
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
OUT = ROOT / "runs" / "audit" / "fuse_cached"

# The SOUP member has no cached prediction file, so its three constituents (S1, S3, T1) vote
# separately here.  That makes the absolute number differ from the submitted 0.8590, but the
# single-vs-dual comparison inside one member set stays valid.
# PRODUCTION member set, exactly as submitted: the soup votes once at 1280.
SINGLE = {
    "F": "F_1280_489.json", "B": "B_1280_489.json", "H1": "H1_1024_489.json",
    "D": "D_1024_489.json", "G": "G_1024_489.json", "S2": "S2_1280_489.json",
    "SOUP": "SOUP_1280_489.json",
}
# Same seven members, but each votes at BOTH 1024 and 1280 (14 sources).  This is pure extra
# test-time information: the same weights, the same confidence floor, only a second scale.
DUAL = {
    "F_1280": "F_1280_489.json", "F_1024": "F_1024_489.json",
    "B_1280": "B_1280_489.json", "B_1024": "B_1024_489.json",
    "H1_1280": "H1_1280_489.json", "H1_1024": "H1_1024_489.json",
    "D_1280": "D_1280_489.json", "D_1024": "D_1024_489.json",
    "G_1280": "G_1280_489.json", "G_1024": "G_1024_489.json",
    "S2_1280": "S2_1280_489.json", "S2_1024": "S2_1024_489.json",
    "SOUP_1280": "SOUP_1280_489.json", "SOUP_1024": "SOUP_1024_489.json",
}


def iou_mat(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between xywh arrays (N,4) and (1,4) broadcast."""
    ax1, ay1 = a[:, 0], a[:, 1]
    ax2, ay2 = ax1 + a[:, 2], ay1 + a[:, 3]
    bx1, by1 = b[:, 0], b[:, 1]
    bx2, by2 = bx1 + b[:, 2], by1 + b[:, 3]
    ix1, iy1 = np.maximum(ax1, bx1), np.maximum(ay1, by1)
    ix2, iy2 = np.minimum(ax2, bx2), np.minimum(ay2, by2)
    iw, ih = np.maximum(0, ix2 - ix1), np.maximum(0, iy2 - iy1)
    inter = iw * ih
    union = a[:, 2] * a[:, 3] + b[:, 2] * b[:, 3] - inter
    return np.where(union > 0, inter / union, 0.0)


def wbf(sources: list[dict], iou_thr: float) -> list[dict]:
    """sources: list of {boxes: (N,4), scores: (N,)} -> fused list of dicts."""
    allb, alls, allm = [], [], []
    for mi, s in enumerate(sources):
        for k in range(len(s["boxes"])):
            allb.append(s["boxes"][k])
            alls.append(s["scores"][k])
            allm.append(mi)
    if not allb:
        return []
    allb = np.asarray(allb, dtype=np.float32)
    alls = np.asarray(alls, dtype=np.float32)
    allm = np.asarray(allm, dtype=np.int64)
    order = np.argsort(-alls)
    allb, alls, allm = allb[order], alls[order], allm[order]
    n_src = len(sources)
    used = np.zeros(len(alls), dtype=bool)
    out = []
    for i in range(len(alls)):
        if used[i]:
            continue
        # iou_mat broadcasts one box against N boxes and returns shape (N,), not (N,1)
        ious = iou_mat(allb, allb[i: i + 1])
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
        kk = np.asarray(keep, dtype=np.int64)
        w = alls[kk]
        if w.sum() <= 0:
            w = np.ones_like(w)
        box = (allb[kk] * w[:, None]).sum(0) / w.sum()
        score = float(alls[kk].mean() * len(seen) / n_src)
        out.append({"bbox": box.tolist(), "score": score})
    out.sort(key=lambda d: -d["score"])
    return out


def load(name: str) -> dict:
    """Load one cached prediction file.

    Cache layout (written by the single-model evaluation pass):
        { "<image_id>": [ [class_id, score, [x1, y1, x2, y2]], ... ] }
    Class ids follow the training label order, and boxes are xyxy; everything downstream here
    works in xywh, so convert on the way in.
    """
    p = CACHE / name
    data = json.loads(p.read_text(encoding="utf-8"))
    out: dict[tuple[int, str], list[dict]] = {}
    for img_id, recs in data.items():
        try:
            # the cache stores 0-based image ids while gt.json stores 1-based ids; without this
            # +1 every prediction shifts one image and the whole comparison is silently wrong
            iid = int(img_id) + 1
        except (TypeError, ValueError):
            continue
        for rec in recs:
            try:
                ci, score, box = rec
            except (TypeError, ValueError):
                continue
            ci = int(ci)
            if not (0 <= ci < len(CLASSES)):
                continue
            x1, y1, x2, y2 = (float(v) for v in box)
            out.setdefault((iid, CLASSES[ci]), []).append(
                {"bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(score)})
    return out


def score_fused(gt: dict, fused: list[dict], tag: str, ids: set[int] | None = None) -> dict:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    imgs = [im for im in gt["images"] if ids is None or im["id"] in ids]
    anns = [a for a in gt["annotations"] if ids is None or a["image_id"] in ids]
    g = OUT / f"_g_{tag}.json"
    p = OUT / f"_p_{tag}.json"
    g.write_text(json.dumps({"images": imgs, "annotations": anns,
                             "categories": gt["categories"]}), encoding="utf-8")
    p.write_text(json.dumps(fused), encoding="utf-8")
    with contextlib.redirect_stdout(io.StringIO()):
        cg = COCO(str(g))
        cd = cg.loadRes(str(p))
        ev = COCOeval(cg, cd, "bbox")
        ev.params.iouThrs = np.array([0.5])
        ev.evaluate()
        ev.accumulate()
    prec = ev.eval["precision"]
    per = {}
    for k, c in enumerate(CLASSES):
        arr = prec[0, :, k, 0, 2]
        arr = arr[arr > -1]
        per[c] = float(np.mean(arr)) if arr.size else float("nan")
    g.unlink(missing_ok=True)
    p.unlink(missing_ok=True)
    vals = [v for v in per.values() if not np.isnan(v)]
    return {"mAP50": float(np.mean(vals)) if vals else float("nan"), "per_class": per}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scales", choices=("single", "dual"), default="dual")
    ap.add_argument("--iou", default="0.45,0.50,0.55,0.60")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    gt = json.loads(GT_PATH.read_text(encoding="utf-8"))
    table = DUAL if args.scales == "dual" else SINGLE
    available = {k: v for k, v in table.items() if (CACHE / v).is_file()}
    print(f"scales={args.scales}  sources={len(available)}: {sorted(available)}")
    missing = [k for k in table if k not in available]
    if missing:
        print(f"  missing caches (need GPU to create): {missing}")
    if not available:
        print("no caches; abort")
        return 1

    loaded = {k: load(v) for k, v in available.items()}
    keys = set()
    for d in loaded.values():
        keys |= set(d.keys())

    rows = []
    for iou_thr in [float(x) for x in args.iou.split(",")]:
        fused = []
        for (img_id, cls) in sorted(keys):
            sources = []
            for k, d in loaded.items():
                recs = d.get((img_id, cls), [])
                if not recs:
                    sources.append({"boxes": np.zeros((0, 4), np.float32),
                                    "scores": np.zeros(0, np.float32)})
                    continue
                bb = np.asarray([r["bbox"] for r in recs], dtype=np.float32)
                ss = np.asarray([r["score"] for r in recs], dtype=np.float32)
                sources.append({"boxes": bb, "scores": ss})
            for f in wbf(sources, iou_thr):
                fused.append({"image_id": img_id, "category_id": cls,
                              "bbox": f["bbox"], "score": f["score"]})
        s = score_fused(gt, fused, f"{args.scales}_{iou_thr}")
        print(f"\niou {iou_thr}: mAP50 {s['mAP50']:.4f}  boxes {len(fused)}")
        for c in CLASSES:
            print(f"   {c:<14}{s['per_class'][c]:.4f}")
        rows.append({"iou": iou_thr, **s, "boxes": len(fused)})

    best = max(rows, key=lambda r: r["mAP50"])
    print(f"\nbest: iou {best['iou']} -> {best['mAP50']:.4f}")
    (OUT / f"fuse_cached_{args.scales}.json").write_text(
        json.dumps(rows, indent=2), encoding="utf-8")
    print(f"-> {OUT / f'fuse_cached_{args.scales}.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
