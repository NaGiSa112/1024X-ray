"""Diagnose data-side opportunities: distributions, weak-class scarcity, size mismatch.

    python src/diag_data_direction.py

Answers three questions that decide which data work is worth doing:

  1. Do the test images look like the training images geometrically?  If the size or
     aspect distribution differs, resolution/augmentation choices validated on our
     validation split may not transfer -- and that would explain why 1280 inference
     helped locally but the mixed-resolution ensemble scored WORSE online.
  2. How scarce is each weak class really, in images and in boxes per image?
  3. How much external labelled data exists for the weak classes (SIXray / PIDray /
     OPIXray are public academic X-ray datasets with knife, wrench, pliers, scissors
     annotations -- the same physical objects as our `tool` and `knife`).
"""

from __future__ import annotations

import collections
from pathlib import Path

import numpy as np
from PIL import Image

CLASSES = ["drinkbottle", "glassbottle", "knife", "laptop",
           "metalbottle", "pressuretank", "tool", "umbrella"]
ROOT = Path(r"E:\X光")


def size_stats(files, n=400):
    ws, hs = [], []
    for p in files[:n]:
        try:
            with Image.open(p) as im:
                w, h = im.size
            ws.append(w)
            hs.append(h)
        except Exception:  # noqa: BLE001
            pass
    return np.array(ws, dtype=float), np.array(hs, dtype=float)


def main() -> int:
    tr = sorted((ROOT / "data" / "yolo" / "images" / "train").glob("*.jpg"))
    te = sorted((ROOT / "data" / "test2").glob("*.jpg"))
    print(f"train images {len(tr)}   test images {len(te)}")

    wt, ht = size_stats(tr)
    we, he = size_stats(te)
    print("\n=== image geometry (sample 400) ===")
    for name, w, h in (("train", wt, ht), ("test2", we, he)):
        print(f"  {name:<6} width median {np.median(w):>6.0f} (p10 {np.percentile(w,10):>5.0f} "
              f"p90 {np.percentile(w,90):>5.0f})   height median {np.median(h):>6.0f} "
              f"(p10 {np.percentile(h,10):>5.0f} p90 {np.percentile(h,90):>5.0f})")
    print(f"  aspect median: train {np.median(wt/max(ht.mean(),1)):.3f}  test2 {np.median(we/max(he.mean(),1)):.3f}")
    print(f"  area median  : train {np.median(wt*ht)/1e6:.2f} MP   test2 {np.median(we*he)/1e6:.2f} MP")

    # 尺寸差异的判定
    ratio_w = np.median(we) / max(np.median(wt), 1)
    ratio_h = np.median(he) / max(np.median(ht), 1)
    print(f"\n  test/train median ratio: width {ratio_w:.3f}  height {ratio_h:.3f}")
    if 0.9 < ratio_w < 1.1 and 0.9 < ratio_h < 1.1:
        print("  -> geometry matches; resolution findings should transfer")
    else:
        print("  -> geometry DIFFERS; resolution/aug choices validated on val may not transfer")

    print("\n=== weak classes in training labels ===")
    lbl = ROOT / "data" / "yolo" / "labels" / "train"
    boxes = collections.Counter()
    imgs = collections.Counter()
    per_img = collections.defaultdict(list)
    for f in lbl.glob("*.txt"):
        seen = collections.Counter()
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                c = CLASSES[int(float(line.split()[0]))]
                boxes[c] += 1
                seen[c] += 1
        for c, k in seen.items():
            imgs[c] += 1
            per_img[c].append(k)
    print(f"  {'class':<14}{'boxes':>7}{'images':>8}{'boxes/img median':>18}{'max':>6}")
    for c in CLASSES:
        arr = np.array(per_img[c]) if per_img[c] else np.array([0])
        print(f"  {c:<14}{boxes[c]:>7}{imgs[c]:>8}{np.median(arr):>18.0f}{arr.max():>6}")

    print("\n  image-level scarcity: share of training images containing the class")
    for c in ("tool", "pressuretank", "drinkbottle", "knife"):
        print(f"    {c:<14}{imgs[c]/len(tr)*100:5.1f}%   ({imgs[c]} of {len(tr)})")

    print("\n=== external labelled X-ray datasets for weak classes ===")
    print("  SIXray  : 1,059,231 images, 8,929 labelled (gun/knife/wrench/pliers/scissors)")
    print("  PIDray  :   124,486 images, 12 classes (incl. knife/pliers/wrench/hammer/scissors)")
    print("  OPIXray :     8,885 images, 5 classes, all knife types")
    print("  HiXray  :    24,424 images, 8 classes")
    print("\n  these carry REAL annotation for exactly our weak classes;")
    print("  the copy-paste experiment used SYNTHETIC crops from our own 126 tool boxes")
    print("  and failed, but real images would add genuine appearance variety.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
