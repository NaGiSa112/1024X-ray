"""Build a 10-class dataset in the EDS label space, so fork models need no head rebuild.

    python src/build_eds10_dataset.py

Why this exists.  ultralytics rebuilds the model from its yaml on every training start,
calling parse_model, which has no channel rules for the fork's custom modules
(UpsampleAdd concatenates two feature maps; LIM_DFPN/DOAM rewarp channels).  Patching
parse_model is possible but invasive.  Keeping the class count at the checkpoint's own
10 means ultralytics sees nc unchanged and never re-parses, so the custom architectures
train as-is.

The mapping is by NAME and only where semantics genuinely agree:

    ours            -> EDS              note
    drinkbottle     -> plasticbottle    a plastic bottle is a drink bottle
    glassbottle     -> glassbottle      identical
    knife           -> knife            identical
    laptop          -> laptop           identical
    umbrella        -> umbrella         identical
    pressuretank    -> pressure         pressurised container
    metalbottle     -> (dropped)        EDS has no metal bottle class
    tool            -> (dropped)        'scissor' is only a subset of our tool

Dropping two classes is acceptable because WBF fuses each class independently: a member
that predicts only 6 classes simply does not vote on the other two, and those classes
still get all the other members.  Crucially the two dropped classes are NOT the ones we
are weakest on -- drinkbottle (0.663) and pressuretank (0.753) are both kept.

Empty-after-remap images are still kept (they become background images, which is valid
negative training signal) but the count is reported so it is a deliberate choice.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
from pathlib import Path

ROOT = Path(r"E:\X光")
SRC = ROOT / "data" / "yolo_night75b"
DST = ROOT / "data" / "yolo_eds10"

OURS = ["drinkbottle", "glassbottle", "knife", "laptop",
        "metalbottle", "pressuretank", "tool", "umbrella"]
EDS = ["plasticbottle", "knife", "scissor", "laptop", "umbrella",
       "lighter", "device", "powerbank", "pressure", "glassbottle"]
NAME_MAP = {
    "drinkbottle": "plasticbottle",
    "glassbottle": "glassbottle",
    "knife": "knife",
    "laptop": "laptop",
    "umbrella": "umbrella",
    "pressuretank": "pressure",
}
EDS_INDEX = {n: i for i, n in enumerate(EDS)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    stats = {"train": {"images": 0, "kept": 0, "boxes_in": 0, "boxes_out": 0,
                       "empty_after": 0, "per_class": collections.Counter()},
             "val": {}}
    stats["val"] = {k: (collections.Counter() if k == "per_class" else 0)
                    for k in stats["train"]}

    for split in ("train", "val"):
        src_img = SRC / "images" / split
        src_lbl = SRC / "labels" / split
        dst_img = DST / "images" / split
        dst_lbl = DST / "labels" / split
        if not args.dry_run:
            dst_img.mkdir(parents=True, exist_ok=True)
            dst_lbl.mkdir(parents=True, exist_ok=True)
        st = stats[split]
        for img in sorted(src_img.glob("*.jpg")):
            st["images"] += 1
            lbl = src_lbl / f"{img.stem}.txt"
            lines_out = []
            if lbl.exists():
                for line in lbl.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    q = line.split()
                    ours = OURS[int(float(q[0]))]
                    st["boxes_in"] += 1
                    eds_name = NAME_MAP.get(ours)
                    if eds_name is None:
                        continue
                    lines_out.append(f"{EDS_INDEX[eds_name]} " + " ".join(q[1:5]))
                    st["boxes_out"] += 1
                    st["per_class"][eds_name] += 1
            if not lines_out:
                st["empty_after"] += 1
            if not args.dry_run:
                dst_i = dst_img / img.name
                if not dst_i.exists():
                    try:
                        os.link(img, dst_i)
                    except OSError:
                        dst_i.write_bytes(img.read_bytes())
                (dst_lbl / f"{img.stem}.txt").write_text(
                    "\n".join(lines_out) + ("\n" if lines_out else ""), encoding="utf-8")
            st["kept"] += 1

    for split in ("train", "val"):
        st = stats[split]
        print(f"{split}: {st['kept']}/{st['images']} images, "
              f"boxes {st['boxes_in']} -> {st['boxes_out']}, "
              f"images with no box left: {st['empty_after']}")
        print(f"  per class: {dict(st['per_class'])}")

    if not args.dry_run:
        yaml_lines = [f"path: {DST.as_posix()}",
                      f"train: {(DST / 'images' / 'train').as_posix()}",
                      f"val: {(DST / 'images' / 'val').as_posix()}",
                      "nc: 10", "names:"]
        yaml_lines += [f"  {i}: {n}" for i, n in enumerate(EDS)]
        (DST / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
        meta = {"mapping": NAME_MAP, "eds_classes": EDS,
                "dropped": [c for c in OURS if c not in NAME_MAP],
                "counts": {s: {k: (dict(v) if k == "per_class" else v)
                               for k, v in stats[s].items()} for s in stats}}
        (DST / "remap_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"\n-> {DST / 'data.yaml'}")
        print(f"-> {DST / 'remap_meta.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
