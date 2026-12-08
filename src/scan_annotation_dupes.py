"""Find duplicate content among the annotation candidates, and reuse existing labels.

    python src/scan_annotation_dupes.py
    python src/scan_annotation_dupes.py --apply    # copy GT from an equivalent train image

Why this matters.  The annotation workspace mixes two pools that are known to overlap: 213
test2 images are byte-identical to training images (measured earlier as a 9.2% leak), so a
`t2_` candidate can be the same bag as a `tr_` candidate -- or the same bag as a training
image that already carries ground truth.  Annotating those by hand twice is waste, and
labelling them differently would inject contradictory supervision.

Detection is deliberately cheap and offline: exact MD5 for identical files, plus a 64-bit
difference hash compared with a small Hamming threshold for re-encoded or slightly cropped
copies.  No pip installs.

What `--apply` does (opt-in, additive only):
  * for a `t2_` image whose content matches a TRAIN image that has a label file, copy that
    label over the pre-filled proposal, because real ground truth beats a model proposal
  * never deletes an image and never overwrites a `tr_` label that came from training GT
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from PIL import Image

ROOT = Path(r"E:\X光")
WS = ROOT / "runs" / "annotation" / "WORKSPACE"
IMGS = WS / "images"
LBL = WS / "labels"
TRAIN_IMG = ROOT / "data" / "yolo" / "images" / "train"
TRAIN_LBL = ROOT / "data" / "yolo" / "labels" / "train"


def md5(p: Path) -> str:
    h = hashlib.md5()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dhash(p: Path, size: int = 8) -> int:
    with Image.open(p) as im:
        im = im.convert("L").resize((size + 1, size), Image.BILINEAR)
        px = list(im.getdata())
    bits = 0
    idx = 0
    for row in range(size):
        for col in range(size):
            left = px[row * (size + 1) + col]
            right = px[row * (size + 1) + col + 1]
            if left > right:
                bits |= 1 << idx
            idx += 1
    return bits


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--max-dist", type=int, default=6)
    args = ap.parse_args()

    files = sorted(IMGS.glob("*.jpg"))
    print(f"scanning {len(files)} candidate images")
    info = []
    for p in files:
        info.append({"name": p.name, "md5": md5(p), "dhash": dhash(p), "size": p.stat().st_size})

    # exact duplicates
    groups: list[list[str]] = []
    by_md5: dict[str, list[str]] = {}
    for r in info:
        by_md5.setdefault(r["md5"], []).append(r["name"])
    for names in by_md5.values():
        if len(names) > 1:
            groups.append(names)

    # near duplicates
    near = []
    used = {n for g in groups for n in g}
    for i in range(len(info)):
        for j in range(i + 1, len(info)):
            a, b = info[i], info[j]
            if a["name"] in used and b["name"] in used:
                continue
            d = hamming(a["dhash"], b["dhash"])
            if d <= args.max_dist and abs(a["size"] - b["size"]) / max(a["size"], b["size"]) < 0.25:
                near.append((d, a["name"], b["name"]))

    print(f"\n=== exact duplicates: {len(groups)} group(s) ===")
    for g in groups:
        print(f"  {g}")
    print(f"\n=== near duplicates (dhash<= {args.max_dist}): {len(near)} pair(s) ===")
    for d, a, b in sorted(near)[:40]:
        print(f"  d={d:2d}  {a}  <->  {b}")

    # does a t2_ candidate match a TRAINING image with ground truth?
    print("\n=== t2_ candidates that exist in the training set (GT reusable) ===")
    train_md5 = {}
    for p in TRAIN_IMG.glob("*.jpg"):
        train_md5[md5(p)] = p.stem
    reuse = []
    for r in info:
        if not r["name"].startswith("t2_"):
            continue
        stem = train_md5.get(r["md5"])
        if stem and (TRAIN_LBL / f"{stem}.txt").is_file():
            reuse.append({"t2": r["name"], "train_stem": stem})
            print(f"  {r['name']}  ==  train/{stem}.jpg")
    if not reuse:
        print("  (none)")

    if args.apply and reuse:
        applied = 0
        for rec in reuse:
            src = TRAIN_LBL / f"{rec['train_stem']}.txt"
            dst = LBL / (Path(rec["t2"]).stem + ".txt")
            orig = WS / "labels_orig" / (Path(rec["t2"]).stem + ".txt")
            orig.parent.mkdir(parents=True, exist_ok=True)
            if dst.is_file() and not orig.is_file():
                shutil.copy2(dst, orig)
            dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
            applied += 1
        print(f"\napplied: copied training GT into {applied} t2_ label file(s)")

    (WS / "dupes.json").write_text(json.dumps(
        {"exact_groups": groups, "near_pairs": [[d, a, b] for d, a, b in sorted(near)],
         "t2_matches_train": reuse}, indent=2), encoding="utf-8")
    print(f"\n-> {WS / 'dupes.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
