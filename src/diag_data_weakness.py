"""Inventory every measurable data weakness, measured in ORIGINAL pixels.

    python src/diag_data_weakness.py

Why original pixels: earlier audits reported box sizes at 1024 inference scale, which
flatters them.  The median image is only ~400x400, so a "11x18 px at 1024" glass bottle
is roughly 4x7 px in the actual file -- below what any detector can localise.  Reporting
sizes at native resolution is the only way to see which targets are fundamentally
undetectable versus merely small.

Sections:
  1. per-class box size at native resolution, and the share below 8/16/32 px
  2. boxes touching the image border (likely truncated objects)
  3. boxes per image per class (sparsity / clustering)
  4. class co-occurrence with glassbottle (does the dominant class suppress the others)
  5. aspect-ratio extremes and near-full-frame boxes
  6. known audit findings carried over (duplicates, leaks, contradictory labels)
"""

from __future__ import annotations

import collections
import json
from pathlib import Path

import numpy as np
from PIL import Image

CLASSES = ["drinkbottle", "glassbottle", "knife", "laptop",
           "metalbottle", "pressuretank", "tool", "umbrella"]
ROOT = Path(r"E:\X光")
IMG = ROOT / "data" / "yolo" / "images" / "train"
LBL = ROOT / "data" / "yolo" / "labels" / "train"
VAL_LBL = ROOT / "data" / "yolo_night75b" / "labels" / "val"


def main() -> int:
    sizes = {c: [] for c in CLASSES}
    border = collections.Counter()
    per_img = collections.defaultdict(list)
    cooccur = collections.Counter()
    aspect = {c: [] for c in CLASSES}
    full_frame = collections.Counter()
    n_boxes = 0

    image_cache: dict[str, tuple[int, int]] = {}
    for f in sorted(LBL.glob("*.txt")):
        stem = f.stem
        if stem not in image_cache:
            p = IMG / f"{stem}.jpg"
            if not p.exists():
                continue
            try:
                with Image.open(p) as im:
                    image_cache[stem] = im.size
            except Exception:  # noqa: BLE001
                continue
        W, H = image_cache[stem]
        seen = collections.Counter()
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            q = line.split()
            ci = int(float(q[0]))
            name = CLASSES[ci]
            cx, cy, bw, bh = map(float, q[1:5])
            w_px, h_px = bw * W, bh * H
            x1, y1 = (cx - bw / 2) * W, (cy - bh / 2) * H
            x2, y2 = (cx + bw / 2) * W, (cy + bh / 2) * H
            sizes[name].append((w_px, h_px))
            aspect[name].append(max(w_px, h_px) / max(min(w_px, h_px), 1e-6))
            if (w_px * h_px) > 0.8 * W * H:
                full_frame[name] += 1
            if x1 <= 1 or y1 <= 1 or x2 >= W - 1 or y2 >= H - 1:
                border[name] += 1
            seen[name] += 1
            n_boxes += 1
        for c, k in seen.items():
            per_img[c].append(k)
        if "glassbottle" in seen:
            for c in seen:
                if c != "glassbottle":
                    cooccur[c] += 1

    print(f"images with labels {len(image_cache)}   boxes {n_boxes}")
    print(f"median image size {np.median([v[0] for v in image_cache.values()]):.0f} x "
          f"{np.median([v[1] for v in image_cache.values()]):.0f} (native pixels)")

    print("\n=== 1. box size at NATIVE resolution ===")
    print(f"{'class':<14}{'n':>6}{'w med':>7}{'h med':>7}{'geom mean':>11}"
          f"{'<8px':>7}{'<16px':>7}{'<32px':>7}")
    for c in CLASSES:
        a = np.array(sizes[c], dtype=float)
        if not len(a):
            continue
        g = np.sqrt(a[:, 0] * a[:, 1])
        print(f"{c:<14}{len(a):>6}{np.median(a[:,0]):>7.1f}{np.median(a[:,1]):>7.1f}"
              f"{np.median(g):>11.1f}{(g<8).mean()*100:>6.0f}%{(g<16).mean()*100:>6.0f}%"
              f"{(g<32).mean()*100:>6.0f}%")

    print("\n=== 2. boxes touching the image border (likely truncated) ===")
    for c in CLASSES:
        n = len(sizes[c])
        if n:
            print(f"  {c:<14}{border[c]:>5} / {n:<5}  {border[c]/n*100:5.1f}%")

    print("\n=== 3. boxes per image (sparsity) ===")
    for c in CLASSES:
        arr = np.array(per_img[c]) if per_img[c] else np.array([0])
        print(f"  {c:<14}images {len(per_img[c]):>5}   median {np.median(arr):>3.0f}   "
              f"p90 {np.percentile(arr,90):>3.0f}   max {arr.max():>3.0f}")

    print("\n=== 4. co-occurrence with glassbottle ===")
    print("  (images where the class appears ALONGSIDE glassbottle, out of its own images)")
    for c in CLASSES:
        if c == "glassbottle" or not per_img[c]:
            continue
        print(f"  {c:<14}{cooccur[c]:>5} / {len(per_img[c]):<5}  {cooccur[c]/len(per_img[c])*100:5.1f}%")

    print("\n=== 5. shape extremes ===")
    for c in CLASSES:
        a = np.array(aspect[c], dtype=float) if aspect[c] else np.array([1.0])
        print(f"  {c:<14}aspect p50 {np.median(a):>5.2f}  p90 {np.percentile(a,90):>5.2f}  "
              f"max {a.max():>5.2f}   >80% frame: {full_frame[c]}")

    print("\n=== 6. carried-over audit findings ===")
    for name, path, key in (
        ("duplicate groups", ROOT / "runs/audit/duplicate_audit.json", "duplicate_groups_all"),
        ("cross-split leak groups", ROOT / "runs/audit/duplicate_audit.json",
         "cross_split_duplicate_groups"),
    ):
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
            print(f"  {name:<26}{d.get(key)}")
        except Exception:  # noqa: BLE001
            pass
    try:
        rows = list((ROOT / "runs/audit/conflicts/summary.csv").read_text(
            encoding="utf-8-sig").splitlines())
        import csv as _csv
        recs = list(_csv.DictReader(rows))
        cnt = collections.Counter(r["severity"] for r in recs)
        print(f"  label-conflict groups       {len(recs)}  {dict(cnt)}")
    except Exception:  # noqa: BLE001
        pass

    print("\n=== 7. validation split weakness ===")
    vc = collections.Counter()
    vimg = collections.Counter()
    for f in VAL_LBL.glob("*.txt"):
        seen = set()
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                c = CLASSES[int(float(line.split()[0]))]
                vc[c] += 1
                seen.add(c)
        for c in seen:
            vimg[c] += 1
    print(f"  {'class':<14}{'boxes':>7}{'images':>8}")
    for c in CLASSES:
        print(f"  {c:<14}{vc[c]:>7}{vimg[c]:>8}")
    print(f"  total val images {len(list(VAL_LBL.glob('*.txt')))}  vs boxes {sum(vc.values())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
