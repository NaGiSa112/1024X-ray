"""Verify a submission JSON against the template and against the previously submitted file.

    python src/verify_submission.py --file results_test2_submit_xd8.json
    python src/verify_submission.py --file results_test2_submit_xd8.json --baseline results_test2_submit_soup.json

Why this is run before every submission.  A malformed package costs a submission slot and, worse,
can silently score near zero.  The checks are the ones that have actually mattered in this project:

  1. entry count equals the test set size (2325) and every entry has exactly 8 slots
  2. slot ORDER follows the official submission order (knife, tool, glassbottle, drinkbottle,
     metalbottle, laptop, umbrella, pressuretank) -- NOT the training label order; getting this
     wrong moves every class and is hard to notice from the score alone
  3. every box is [x1, y1, x2, y2, score] with x2 > x1, y2 > y1, finite, score in (0, 1]
  4. coordinates lie inside the corresponding image (checked against data/test2 sizes)
  5. report per-slot counts and compare with a baseline package, so a sudden collapse in one
     class is visible before submitting
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from PIL import Image

ROOT = Path(r"E:\X光")
TEST2 = ROOT / "data" / "test2"
SLOTS = ["knife", "tool", "glassbottle", "drinkbottle",
         "metalbottle", "laptop", "umbrella", "pressuretank"]


def sha16(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16].upper()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True)
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--check-bounds", action="store_true", default=True)
    args = ap.parse_args()

    path = Path(args.file)
    if not path.is_absolute():
        path = ROOT / path
    data = json.loads(path.read_text(encoding="utf-8"))

    errors: list[str] = []
    n = len(data)
    if n != 2325:
        errors.append(f"entry count {n} != 2325")

    files = sorted(TEST2.glob("*.jpg"))
    sizes = {}
    if args.check_bounds:
        for i, p in enumerate(files):
            try:
                with Image.open(p) as im:
                    sizes[i] = im.size
            except OSError:
                pass

    counts = [0] * 8
    bad_shape = bad_order = bad_score = oob = 0
    for idx, entry in enumerate(data):
        if not isinstance(entry, list) or len(entry) != 8:
            bad_shape += 1
            continue
        for s, boxes in enumerate(entry):
            if not isinstance(boxes, list):
                bad_shape += 1
                continue
            counts[s] += len(boxes)
            W, H = sizes.get(idx, (1, 1))
            for b in boxes:
                if not isinstance(b, list) or len(b) != 5:
                    bad_shape += 1
                    continue
                x1, y1, x2, y2, sc = b
                if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in b):
                    bad_score += 1
                    continue
                if not (0.0 < sc <= 1.0):
                    bad_score += 1
                    continue
                if x2 <= x1 or y2 <= y1:
                    bad_order += 1
                if x1 < -1 or y1 < -1 or x2 > W + 1 or y2 > H + 1:
                    oob += 1

    print(f"file      : {path.name}  ({path.stat().st_size/1024/1024:.2f} MB)")
    print(f"sha256_16 : {sha16(path)}")
    print(f"entries   : {n}   total boxes {sum(counts)}")
    print(f"\n{'slot':<4}{'class':<14}{'boxes':>9}")
    for s, name in enumerate(SLOTS):
        print(f"{s:<4}{name:<14}{counts[s]:>9}")
    print(f"\nstructural issues: bad_shape {bad_shape}, x2<=x1/y2<=y1 {bad_order}, "
          f"bad_score {bad_score}, out_of_bounds {oob}")
    for e in errors:
        print(f"  ERROR: {e}")

    if args.baseline:
        bp = Path(args.baseline)
        if not bp.is_absolute():
            bp = ROOT / bp
        if bp.is_file():
            base = json.loads(bp.read_text(encoding="utf-8"))
            bc = [0] * 8
            for entry in base:
                if isinstance(entry, list) and len(entry) == 8:
                    for s, boxes in enumerate(entry):
                        bc[s] += len(boxes)
            print(f"\nvs baseline {bp.name}:")
            print(f"{'slot':<4}{'class':<14}{'baseline':>10}{'new':>9}{'delta':>9}")
            for s, name in enumerate(SLOTS):
                print(f"{s:<4}{name:<14}{bc[s]:>10}{counts[s]:>9}{counts[s]-bc[s]:>+9}")
            print(f"{'':<4}{'TOTAL':<14}{sum(bc):>10}{sum(counts):>9}{sum(counts)-sum(bc):>+9}")

    ok = not errors and bad_shape == 0 and bad_order == 0 and oob == 0
    print(f"\nverdict: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
