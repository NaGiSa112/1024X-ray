"""Build a single-class dataset and evaluate a single-class model, to separate "cannot learn" from
"loses to class competition".

    python src/build_single_class.py --class drinkbottle
    python src/eval_single_class.py --class drinkbottle --weights runs/first_test/SC_drink/weights/best_map50.pt

Why.  drinkbottle has 1,479 training boxes -- more than knife (384), whose AP is 0.825 while
drinkbottle sits at 0.650.  Data quantity is therefore not the explanation, and the two remaining
candidates need opposite fixes:

  * CLASS COMPETITION -- the bottle classes (drink / glass / metal / pressuretank) look alike, so one
    head spreads probability across four similar categories.  A dedicated binary detector would then
    score much higher, and a per-class specialist ensemble would be worth building.
  * LABEL AMBIGUITY -- the same physical object is sometimes labelled drinkbottle and sometimes
    glassbottle or pressuretank.  Then a specialist also caps low, and no amount of modelling helps.

The dataset keeps every image but only the boxes of the chosen class, so images without that class
become legitimate negatives (background) -- which is exactly the supervision a specialist needs.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

ROOT = Path(r"E:\X光")
BASE = ROOT / "data" / "yolo_x_semi"
CLASSES = ["drinkbottle", "glassbottle", "knife", "laptop",
           "metalbottle", "pressuretank", "tool", "umbrella"]


def link(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        dst.write_bytes(src.read_bytes())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--class", dest="cls", required=True, choices=CLASSES)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ci = CLASSES.index(args.cls)
    out = ROOT / (args.out or f"data/yolo_sc_{args.cls}")
    src_img = BASE / "images" / "train"
    src_lbl = BASE / "labels" / "train"
    out_img = out / "images" / "train"
    out_lbl = out / "labels" / "train"
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    kept = 0
    images = 0
    positives = 0
    for img in sorted(src_img.glob("*.jpg")):
        link(img, out_img / img.name)
        lines = []
        lab = src_lbl / f"{img.stem}.txt"
        if lab.is_file():
            for ln in lab.read_text(encoding="utf-8").splitlines():
                q = ln.split()
                if len(q) >= 5 and int(float(q[0])) == ci:
                    # remap to class 0 for the single-class model
                    lines.append("0 " + " ".join(q[1:5]))
        if lines:
            positives += 1
            kept += len(lines)
        # images without this class keep an EMPTY label file: they are background, not unlabelled
        (out_lbl / f"{img.stem}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        images += 1

    # Validation labels must be filtered the same way: the shared 489-image val split carries
    # 8-class labels, and pointing nc=1 training at them would feed class ids 0..7 into a 1-class model.
    val_src_img = ROOT / "data" / "yolo_semi2" / "images" / "val"
    val_src_lbl = ROOT / "data" / "yolo_semi2" / "labels" / "val"
    out_val_img = out / "images" / "val"
    out_val_lbl = out / "labels" / "val"
    out_val_img.mkdir(parents=True, exist_ok=True)
    out_val_lbl.mkdir(parents=True, exist_ok=True)
    val_boxes = 0
    for img in sorted(val_src_img.glob("*.jpg")):
        link(img, out_val_img / img.name)
        lines = []
        lab = val_src_lbl / f"{img.stem}.txt"
        if lab.is_file():
            for ln in lab.read_text(encoding="utf-8").splitlines():
                q = ln.split()
                if len(q) >= 5 and int(float(q[0])) == ci:
                    lines.append("0 " + " ".join(q[1:5]))
        val_boxes += len(lines)
        (out_val_lbl / f"{img.stem}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    yaml_lines = [f"path: {out.as_posix()}",
                  f"train: {out_img.as_posix()}",
                  f"val: {out_val_img.as_posix()}",
                  "nc: 1", "names:", "  0: " + args.cls]
    (out / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
    print(f"{args.cls}: {images} train images, {positives} with the class, {kept} boxes")
    print(f"  val: {val_boxes} boxes in the 489-image split")
    print(f"-> {out / 'data.yaml'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
