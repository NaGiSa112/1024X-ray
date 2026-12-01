"""Convert OPIXray into our YOLO layout and merge it as extra TRAINING data only.

    python src/build_external_merge.py --dry-run
    python src/build_external_merge.py

Mapping decision (verified by rendering 24 samples of our own classes first):

    OPIXray class       -> our class   reason
    Folding_Knife       -> knife       folding blade, same object as our small knives
    Straight_Knife      -> knife       straight blade
    Utility_Knife       -> knife       box cutter, a bladed item
    Scissor             -> tool        our `tool` class contains scissors
    Multi-tool_Knife    -> tool        our `tool` class contains multi-tools

The mapping is deliberately ONE-WAY into the two weak classes: knife has 384 boxes and
tool only 126, while OPIXray contributes 4033 knife and 3106 tool boxes.  Nothing is
copied into the six classes that are already well populated.

Two properties matter for correctness:
  * external images go into TRAIN ONLY -- the validation split must stay untouched or
    every number becomes incomparable with the whole experiment history
  * images are hard-linked, not copied, so the 2.4 GB is not duplicated on disk

Safety: images whose annotations fall outside the image, or that produce zero valid
boxes after conversion, are dropped and counted rather than silently written.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
from pathlib import Path

from PIL import Image

CLASSES = ["drinkbottle", "glassbottle", "knife", "laptop",
           "metalbottle", "pressuretank", "tool", "umbrella"]
MAP = {
    "Folding_Knife": "knife",
    "Straight_Knife": "knife",
    "Utility_Knife": "knife",
    "Scissor": "tool",
    "Multi-tool_Knife": "tool",
}
SRC = Path(r"E:\X光\data\external\OPIXray\extracted")
DST = Path(r"E:\X光\data\yolo_ext")
PREFIX = "opx_"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    ann_dirs = [SRC / "train" / "train_annotation", SRC / "test" / "test_annotation"]
    img_dirs = [SRC / "train" / "train_image", SRC / "test" / "test_image"]

    # annotation -> (image path, [(class, x1,y1,x2,y2)])
    per_image: dict[str, list] = {}
    for ad in ann_dirs:
        for f in sorted(ad.glob("*.txt")):
            key = f.stem
            recs = []
            for line in f.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                q = line.split()
                if len(q) < 6:
                    continue
                fn, cname = q[0], q[1]
                if cname not in MAP:
                    continue
                x1, y1, x2, y2 = map(float, q[2:6])
                recs.append((MAP[cname], x1, y1, x2, y2))
            if recs:
                per_image[key] = recs

    print(f"annotation files with usable boxes: {len(per_image)}")

    raw_counts = collections.Counter()
    for recs in per_image.values():
        for r in recs:
            raw_counts[r[0]] += 1
    print(f"boxes before filtering: {dict(raw_counts)}")

    out_img = DST / "images" / "train"
    out_lbl = DST / "labels" / "train"
    if not args.dry_run:
        out_img.mkdir(parents=True, exist_ok=True)
        out_lbl.mkdir(parents=True, exist_ok=True)

    written = 0
    dropped_missing = 0
    dropped_empty = 0
    dropped_oob = 0
    counts = collections.Counter()
    sizes = []

    for key, recs in per_image.items():
        src_img = None
        for d in img_dirs:
            cand = d / f"{key}.jpg"
            if cand.exists():
                src_img = cand
                break
        if src_img is None:
            dropped_missing += 1
            continue
        try:
            with Image.open(src_img) as im:
                W, H = im.size
        except Exception:  # noqa: BLE001
            dropped_missing += 1
            continue
        sizes.append((W, H))

        lines = []
        for cname, x1, y1, x2, y2 in recs:
            # clamp to the frame; drop boxes that do not overlap it at all
            x1, x2 = max(0.0, min(x1, W)), max(0.0, min(x2, W))
            y1, y2 = max(0.0, min(y1, H)), max(0.0, min(y2, H))
            if x2 - x1 < 2 or y2 - y1 < 2:
                dropped_oob += 1
                continue
            cx, cy = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H
            bw, bh = (x2 - x1) / W, (y2 - y1) / H
            lines.append(f"{CLASSES.index(cname)} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            counts[cname] += 1
        if not lines:
            dropped_empty += 1
            continue

        if not args.dry_run:
            dst_img = out_img / f"{PREFIX}{key}.jpg"
            dst_lbl = out_lbl / f"{PREFIX}{key}.txt"
            if not dst_img.exists():
                try:
                    os.link(src_img, dst_img)          # hard link: no extra disk
                except OSError:
                    dst_img.write_bytes(src_img.read_bytes())
            dst_lbl.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written += 1

    print(f"\nimages kept      : {written}")
    print(f"  missing image  : {dropped_missing}")
    print(f"  no valid box   : {dropped_empty}")
    print(f"  out-of-frame   : {dropped_oob} boxes dropped")
    print(f"boxes written    : {dict(counts)}")
    if sizes:
        ws = sorted(s[0] for s in sizes)
        hs = sorted(s[1] for s in sizes)
        print(f"image size median: {ws[len(ws)//2]} x {hs[len(hs)//2]}  (ours ~409 x 404)")

    if not args.dry_run:
        meta = {
            "source": "OPIXray (airport security, 5 knife types)",
            "mapping": MAP,
            "images": written,
            "boxes": dict(counts),
            "split": "train only",
            "prefix": PREFIX,
        }
        (DST / "external_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"\n-> {out_img}")
        print(f"-> {DST / 'external_meta.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
