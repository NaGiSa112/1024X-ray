"""Wait for the tool-annotation model, then evaluate it against the control with 5-fold pairing.

    python src/overnight_tool_eval.py
    python src/overnight_tool_eval.py --wait-min 100

Why 5-fold pairing instead of a single number.  The four reviewers established that a single
489-image AP cannot resolve a ~1 point difference, and that fold composition dominates
(one fold can hold a single `tool` box).  So this reports, for both the treatment
(TH_toolhard: base data + 9 corrected labels + 19 human-verified test2 images) and the control
(X0_ctrl: identical recipe without them):

  * per-fold AP for the 8-class mean, the 7-class mean excluding tool, and tool alone
  * the PAIRED per-fold difference, whose standard deviation is the real noise floor

A gain is only believable if |mean paired delta| exceeds about 2 sd.  Tool AP is reported
separately because it is the one class this experiment targets and the one class with the
fewest boxes (12), so it must not be hidden inside a mean.

The control is re-evaluated here rather than reused from an earlier log, because the earlier
numbers came from a different evaluator path; both models are now scored by the same code on
the same folds.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import random
import time
from pathlib import Path

import numpy as np

ROOT = Path(r"E:\X光")
CLASSES = ["drinkbottle", "glassbottle", "knife", "laptop",
           "metalbottle", "pressuretank", "tool", "umbrella"]
GT_PATH = ROOT / "runs" / "audit" / "ensemble" / "20261122_114415_F-B-H1-D-G-S2-S3" / "gt.json"
MODELS = {
    "TH_toolhard": ROOT / "runs/first_test/TH_toolhard/weights/best_map50.pt",
    "X0_ctrl":     ROOT / "runs/first_test/X0_ctrl/weights/best_map50.pt",
}
VAL_IMG = ROOT / "data" / "yolo_night75b" / "images" / "val"
OUT = ROOT / "runs" / "audit" / "tool_annotation"


def score(gt: dict, preds: list[dict], ids: set[int], tag: str) -> dict:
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
        return {"overall": float("nan"), "no_tool": float("nan"), "tool": float("nan")}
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
    nt = [v for k, v in per.items() if k != "tool" and not np.isnan(v)]
    return {"overall": float(np.mean(vals)) if vals else float("nan"),
            "no_tool": float(np.mean(nt)) if nt else float("nan"),
            "tool": per["tool"], "per_class": per}


def predict_all(weights: Path, imgsz: int, gt: dict) -> list[dict]:
    from ultralytics import YOLO
    files = {im["id"]: VAL_IMG / im["file_name"] for im in gt["images"]}
    model = YOLO(str(weights))
    names = list(model.names.values()) if isinstance(model.names, dict) else list(model.names)
    ids = sorted(files)
    preds = []
    for start in range(0, len(ids), 8):
        batch_ids = ids[start: start + 8]
        paths = [str(files[i]) for i in batch_ids]
        with contextlib.redirect_stdout(io.StringIO()):
            res = model.predict(paths, imgsz=imgsz, conf=0.001, iou=0.7, max_det=300,
                                augment=True, verbose=False, device=0)
        for img_id, r in zip(batch_ids, res):
            if r.boxes is None or len(r.boxes) == 0:
                continue
            b = r.boxes.xyxy.cpu().numpy()
            s = r.boxes.conf.cpu().numpy()
            c = r.boxes.cls.cpu().numpy().astype(int)
            for box, sc, ci in zip(b, s, c):
                name = names[int(ci)]
                if name not in CLASSES:
                    continue
                preds.append({"image_id": img_id, "category_id": name,
                              "bbox": [float(box[0]), float(box[1]),
                                       float(box[2] - box[0]), float(box[3] - box[1])],
                              "score": float(sc)})
    return preds


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait-min", type=int, default=120)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    target = MODELS["TH_toolhard"]
    results_csv = target.parent.parent / "results.csv"
    # best_map50.pt appears after the FIRST epoch, so its existence is not readiness.  Wait
    # for the epoch count to reach the planned total (or for the process to stop updating).
    deadline = time.time() + args.wait_min * 60
    planned = 15
    last_rows, stall = -1, 0
    while time.time() < deadline:
        rows = -1
        if results_csv.is_file():
            rows = sum(1 for _ in results_csv.read_text(encoding="utf-8").splitlines()) - 1
        if rows >= planned:
            time.sleep(20)
            break
        if rows == last_rows:
            stall += 1
        else:
            stall = 0
        last_rows = rows
        print(f"  waiting: {rows}/{planned} epochs", flush=True)
        time.sleep(60)
    if not target.is_file():
        print(f"timed out waiting for {target}")
        return 1
    rows = -1
    if results_csv.is_file():
        rows = sum(1 for _ in results_csv.read_text(encoding="utf-8").splitlines()) - 1
    print(f"weights ready: {target}  (epochs completed: {rows})")

    gt = json.loads(GT_PATH.read_text(encoding="utf-8"))
    ids = sorted(im["id"] for im in gt["images"])
    rng = random.Random(args.seed)
    shuffled = ids[:]
    rng.shuffle(shuffled)
    folds = [set(shuffled[i::args.k]) for i in range(args.k)]

    results = {}
    for label, w in MODELS.items():
        if not w.is_file():
            print(f"missing weights for {label}: {w}")
            continue
        for imgsz in (1024, 1280):
            t0 = time.time()
            preds = predict_all(w, imgsz, gt)
            full = score(gt, preds, set(ids), f"{label}_{imgsz}_full")
            f8, f7, ft = [], [], []
            for fi, f in enumerate(folds):
                s = score(gt, preds, f, f"{label}_{imgsz}_f{fi}")
                f8.append(s["overall"])
                f7.append(s["no_tool"])
                ft.append(s["tool"])
            results[f"{label}@{imgsz}"] = {
                "full": full, "fold8": f8, "fold7": f7, "foldtool": ft,
                "secs": round(time.time() - t0, 1)}
            print(f"  {label}@{imgsz}: full {full['overall']:.4f} "
                  f"(tool {full['tool']:.4f})  folds8 {np.mean(f8):.4f}±{np.std(f8, ddof=1):.4f}  "
                  f"tool folds {np.mean(ft):.4f}±{np.std(ft, ddof=1):.4f}  [{results[f'{label}@{imgsz}']['secs']}s]")

    # paired comparisons
    lines = []
    for imgsz in (1024, 1280):
        a = results.get(f"TH_toolhard@{imgsz}")
        b = results.get(f"X0_ctrl@{imgsz}")
        if not a or not b:
            continue
        for name, key in (("8-class", "fold8"), ("7-class", "fold7"), ("tool", "foldtool")):
            d = [y - x for x, y in zip(b[key], a[key])]
            m, sd = float(np.mean(d)), float(np.std(d, ddof=1))
            verdict = "significant" if abs(m) > 2 * sd else "not significant"
            line = (f"{imgsz}  {name:<8} treatment-control {m:+.4f} ± {sd:.4f}  "
                    f"folds {['%+.3f' % v for v in d]}  -> {verdict}")
            print(line)
            lines.append(line)

    (OUT / "tool_annotation_eval.json").write_text(json.dumps(
        {"results": {k: {kk: (vv if kk in ("fold8", "fold7", "foldtool", "secs") else vv)
                         for kk, vv in v.items()} for k, v in results.items()},
         "paired": lines}, indent=2), encoding="utf-8")
    print(f"\n-> {OUT / 'tool_annotation_eval.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
