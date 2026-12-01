"""Build a training set that repeats the images where a class is actually missed.

    python src/build_hard_oversample.py --class drinkbottle --repeat 3

Why this differs from the class-level oversampling tried before (B2): B2 repeated
images according to how many instances of a class they contained.  This repeats images
according to whether the CURRENT model FAILS on them -- the misses recorded by
mine_hard_examples.py.  Those are different sets: an image can contain three drink
bottles and be detected perfectly, while another contains one faint bottle that is
never found.

Evidence this targets: drinkbottle is the weakest class (AP 0.65) and its failure mode
is invisibility, not confusion -- 60 of 148 validation instances are missed outright
while only 2 are misclassified.  Repeating the images where that happens is the
cheapest way to tell the model "look harder here".

Guardrails:
  * the base dataset is kept intact; hard images are added as ADDITIONAL entries
  * val is untouched, so every number stays comparable with the whole history
  * images/labels are hard-linked (no extra disk) and prefixed so they never collide
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

ROOT = Path(r"E:\X光")
IMG = ROOT / "data" / "yolo" / "images" / "train"
LBL = ROOT / "data" / "yolo" / "labels" / "train"
MISSED = ROOT / "runs" / "audit" / "hard_examples" / "missed.json"
DST = ROOT / "data" / "yolo_hard"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--class", dest="cls", default="drinkbottle")
    ap.add_argument("--repeat", type=int, default=3, help="extra copies of each hard image")
    ap.add_argument("--min-iou", type=float, default=0.5,
                    help="treat a GT box as missed when the best matching prediction is below this")
    ap.add_argument("--limit", type=int, default=0, help="cap on hard images (0 = all)")
    args = ap.parse_args()

    if not MISSED.is_file():
        print(f"missing {MISSED}; run src/mine_hard_examples.py first")
        return 1
    data = json.loads(MISSED.read_text(encoding="utf-8"))
    recs = data.get(args.cls) or []
    if not recs:
        print(f"no missed instances recorded for {args.cls}")
        return 1

    # group by image and keep images where the miss is severe (IoU far below threshold)
    per_image: dict[str, list] = {}
    for r in recs:
        if r["iou"] < args.min_iou:
            per_image.setdefault(r["image"], []).append(r)
    hard = sorted(per_image.items(), key=lambda kv: -len(kv[1]))
    if args.limit:
        hard = hard[: args.limit]

    total_missed = sum(len(v) for v in per_image.values())
    print(f"class {args.cls}: {total_missed} missed instances across {len(per_image)} images")
    print(f"selected {len(hard)} hard images, each repeated {args.repeat} extra times")

    out_img = DST / "images" / "train"
    out_lbl = DST / "labels" / "train"
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    written = 0
    for stem, misses in hard:
        src_img = IMG / f"{stem}.jpg"
        src_lbl = LBL / f"{stem}.txt"
        if not src_img.exists() or not src_lbl.exists():
            continue
        for k in range(args.repeat):
            suffix = f"hd{k}_"
            di = out_img / f"{suffix}{stem}.jpg"
            dl = out_lbl / f"{suffix}{stem}.txt"
            if not di.exists():
                try:
                    os.link(src_img, di)
                except OSError:
                    di.write_bytes(src_img.read_bytes())
            dl.write_text(src_lbl.read_text(encoding="utf-8"), encoding="utf-8")
            written += 1

    print(f"extra training entries written: {written}")
    print(f"-> {out_img}")

    meta = {
        "class": args.cls,
        "missed_instances": total_missed,
        "hard_images": len(hard),
        "repeat": args.repeat,
        "entries": written,
        "detail": [{"image": s, "misses": len(m)} for s, m in hard],
    }
    (DST / "hard_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"-> {DST / 'hard_meta.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
