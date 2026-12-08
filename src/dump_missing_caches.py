"""Generate the missing prediction caches needed to test multi-scale voting with the real members.

    python src/dump_missing_caches.py
    python src/dump_missing_caches.py --dry-run

Why.  Multi-scale voting (letting one member vote at both 1024 and 1280) gained +0.59 points on
the nine-source configuration, but that configuration splits the model soup into S1/S3/T1 and is
therefore 1.3 points below the submitted ensemble.  To test the idea against the actual
production member set, the soup needs caches at both resolutions too -- and so do G, H1, D and S2.

Caching reuses `greedy_ensemble.get_preds`, so the boxes, confidence floor (0.001), NMS IoU (0.7),
max_det (300) and TTA setting are byte-identical to every earlier cache. That matters: a slightly
different inference configuration would make the comparison meaningless.

Every cache costs about 40 seconds of GPU, which is why the existing set is incomplete.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(r"E:\X光")
sys.path.insert(0, str(ROOT / "src"))

MANIFEST = ROOT / "runs" / "audit" / "E_content_disjoint_val.txt"
VAL_IMG = ROOT / "data" / "yolo_clean" / "images" / "val"

# (member key, imgsz) pairs we still need
NEEDED = [
    ("SOUP", 1024), ("SOUP", 1280),
    ("G", 1280), ("H1", 1280), ("D", 1280), ("S2", 1024),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    import greedy_ensemble as G

    names = [ln.strip() for ln in MANIFEST.read_text(encoding="utf-8").splitlines() if ln.strip()]
    files = [VAL_IMG / n for n in names]
    missing_files = [f for f in files if not f.is_file()]
    print(f"val manifest: {len(files)} names, {len(missing_files)} missing on disk")

    todo = []
    for key, imgsz in NEEDED:
        if key not in G.MODELS:
            print(f"  {key}: not registered in greedy_ensemble.MODELS -- skipping")
            continue
        p = G.cache_path(key, imgsz, len(files))
        if p.is_file():
            print(f"  {key}@{imgsz}: cache exists")
            continue
        w = G.MODELS[key]
        if not Path(w).is_file():
            print(f"  {key}@{imgsz}: weights missing ({w})")
            continue
        todo.append((key, imgsz))
    print(f"to generate: {todo}")
    if args.dry_run or not todo:
        return 0

    for key, imgsz in todo:
        G.get_preds(key, files, imgsz, conf=0.001, tta=True)
    print("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
