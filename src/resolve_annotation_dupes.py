"""Resolve duplicate candidates in the annotation workspace.

    python src/resolve_annotation_dupes.py             # dry run, prints the plan
    python src/resolve_annotation_dupes.py --apply

Two kinds of redundancy exist in the batch and they need opposite handling:

1. Byte-identical pairs inside the workspace (e.g. t2_00017 == t2_00676).  Labelling both is
   pure waste.  The rule applied here: keep one "primary" per group, copy its label to the
   rest, and mark the rest done so they leave the review queue.  Primary preference is
   `tr_` (has ground truth) > already-edited (has a labels_orig backup) > first by name.

2. `t2_` candidates that are byte-identical to a TRAINING image which already carries ground
   truth.  Those are leaked test images.  Their real GT must replace the model proposal, and
   the image should NOT be added to training again (the same content is already there), so
   they are marked done and recorded in `exclude_from_training.json` for the merge step.

Nothing is deleted: images stay on disk, only labels are written and the done/flag state
changes.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(r"E:\X光")
WS = ROOT / "runs" / "annotation" / "WORKSPACE"
LBL = WS / "labels"
ORIG = WS / "labels_orig"
TRAIN_LBL = ROOT / "data" / "yolo" / "labels" / "train"


def ensure_backup(stem: str) -> None:
    dst = LBL / f"{stem}.txt"
    bak = ORIG / f"{stem}.txt"
    ORIG.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and not bak.is_file():
        shutil.copy2(dst, bak)


def label_lines(stem: str) -> list[str]:
    p = LBL / f"{stem}.txt"
    if not p.is_file():
        return []
    return [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    dupes = json.loads((WS / "dupes.json").read_text(encoding="utf-8"))
    done_path = WS / "done.json"
    done = json.loads(done_path.read_text(encoding="utf-8")) if done_path.is_file() else {}

    actions = []

    # ---- 1. leak images: real GT replaces the proposal, and skip them for training
    excluded = []
    for rec in dupes.get("t2_matches_train", []):
        t2, stem = rec["t2"], rec["train_stem"]
        src = TRAIN_LBL / f"{stem}.txt"
        if not src.is_file():
            continue
        actions.append(("gt", t2, f"copy GT from train/{stem}.txt ({len(src.read_text(encoding='utf-8').splitlines())} boxes)"))
        excluded.append({"image": t2, "reason": "byte-identical to training image",
                         "train_stem": stem})
        done[t2] = True

    # ---- 2. duplicate groups inside the batch
    for group in dupes.get("exact_groups", []):
        def rank(name: str) -> tuple:
            # primary = the copy whose label we trust most: human-edited first, then the one
            # carrying MORE boxes (a richer label), then tr_ over t2_, then name order.
            # Ordering by box count avoids the bug where a 6-box GT overwrote a 7-box GT.
            stem = Path(name).stem
            edited = (ORIG / f"{stem}.txt").is_file()
            n = len(label_lines(stem))
            is_tr = name.startswith("tr_")
            return (0 if edited else 1, -n, 0 if is_tr else 1, name)
        ordered = sorted(group, key=rank)
        primary = ordered[0]
        p_lines = label_lines(Path(primary).stem)
        for other in ordered[1:]:
            o_lines = label_lines(Path(other).stem)
            actions.append(("dup", other, f"synced from {primary} ({len(p_lines)} boxes); "
                                          f"own file had {len(o_lines)}"))
            done[other] = True

    print(f"{'action':<6}{'image':<20}detail")
    for a, n, d in actions:
        print(f"{a:<6}{n:<20}{d}")

    if not args.apply:
        print("\n(dry run -- re-run with --apply to execute)")
        return 0

    # execute: GT copies first
    for rec in dupes.get("t2_matches_train", []):
        t2, stem = rec["t2"], rec["train_stem"]
        src = TRAIN_LBL / f"{stem}.txt"
        if not src.is_file():
            continue
        ensure_backup(Path(t2).stem)
        (LBL / f"{Path(t2).stem}.txt").write_text(src.read_text(encoding="utf-8"),
                                                  encoding="utf-8")

    # then duplicate sync
    for group in dupes.get("exact_groups", []):
        def rank(name: str) -> tuple:
            stem = Path(name).stem
            edited = (ORIG / f"{stem}.txt").is_file()
            n = len(label_lines(stem))
            return (0 if edited else 1, -n, 0 if name.startswith("tr_") else 1, name)
        ordered = sorted(group, key=rank)
        primary = ordered[0]
        text = (LBL / f"{Path(primary).stem}.txt")
        for other in ordered[1:]:
            ensure_backup(Path(other).stem)
            if text.is_file():
                (LBL / f"{Path(other).stem}.txt").write_text(
                    text.read_text(encoding="utf-8"), encoding="utf-8")

    done_path.write_text(json.dumps(done, ensure_ascii=False, indent=1), encoding="utf-8")
    (WS / "exclude_from_training.json").write_text(
        json.dumps(excluded, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\napplied. marked done: {sum(1 for _, n, _ in actions)} images")
    print(f"excluded from training (leak duplicates): {len(excluded)}")
    print(f"-> {WS / 'exclude_from_training.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
