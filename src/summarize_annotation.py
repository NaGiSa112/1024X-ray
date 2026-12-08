"""Summarise what the human changed, and how many tool instances were gained or removed.

    python src/summarize_annotation.py

Compares three label sets for every candidate image:

  labels/        what the reviewer left on disk (the decision)
  labels_orig/   the prefilled proposal from the tool, backed up on first save
  training GT    for `tr_` images, the original ground truth (which had no tool box)

and reports, per class, boxes before -> after, plus the concrete list of images where the
reviewer deleted a proposed tool box (a documented model false positive) or added a tool box
that the model had missed (a documented model false negative).  Those two lists are the
useful by-product of the session even if the retrain gain turns out to be small.
"""

from __future__ import annotations

import collections
import json
from pathlib import Path

ROOT = Path(r"E:\X光")
WS = ROOT / "runs" / "annotation" / "WORKSPACE"
LBL = WS / "labels"
ORIG = WS / "labels_orig"
TRAIN_LBL = ROOT / "data" / "yolo" / "labels" / "train"
CLASSES = ["drinkbottle", "glassbottle", "knife", "laptop",
           "metalbottle", "pressuretank", "tool", "umbrella"]
TOOL = CLASSES.index("tool")


def counts(path: Path) -> collections.Counter:
    c = collections.Counter()
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            q = line.split()
            if q:
                c[int(float(q[0]))] += 1
    return c


def main() -> int:
    done = json.loads((WS / "done.json").read_text(encoding="utf-8")) if (WS / "done.json").is_file() else {}
    flags = json.loads((WS / "flagged.json").read_text(encoding="utf-8")) if (WS / "flagged.json").is_file() else {}
    excl = json.loads((WS / "exclude_from_training.json").read_text(encoding="utf-8")) \
        if (WS / "exclude_from_training.json").is_file() else []
    excluded = {r["image"] for r in excl}

    imgs = sorted((WS / "images").glob("*.jpg"))
    before_total = collections.Counter()
    after_total = collections.Counter()
    edited = []
    tool_added, tool_removed = [], []
    keep_tool_images = 0

    for p in imgs:
        stem = p.stem
        after = counts(LBL / f"{stem}.txt")
        after_total.update(after)
        bak = ORIG / f"{stem}.txt"
        if bak.is_file():
            before = counts(bak)
            before_total.update(before)
            if before != after:
                edited.append((p.name, sum(before.values()), sum(after.values())))
            d_tool = after[TOOL] - before[TOOL]
            if d_tool > 0:
                tool_added.append((p.name, d_tool))
            elif d_tool < 0:
                tool_removed.append((p.name, d_tool))
        else:
            before_total.update(after)     # untouched: same before and after
        if after[TOOL] > 0:
            keep_tool_images += 1

    print(f"candidates: {len(imgs)}   marked done: {sum(1 for k in done)}   flagged: {len(flags)}")
    print(f"excluded as leak-duplicates: {len(excluded)}")
    print(f"\n{'class':<14}{'before':>8}{'after':>8}{'delta':>8}")
    for i, c in enumerate(CLASSES):
        b, a = before_total[i], after_total[i]
        print(f"{c:<14}{b:>8}{a:>8}{a-b:>+8}")

    print(f"\nimages edited by hand: {len(edited)}")
    for n, b, a in edited[:20]:
        print(f"  {n:<20} boxes {b} -> {a}")

    print(f"\n=== model FALSE POSITIVES (tool box deleted by human): {len(tool_removed)} ===")
    for n, d in tool_removed[:30]:
        print(f"  {n:<20} {d:+d} tool box")
    print(f"\n=== model MISSES confirmed (tool box added by human): {len(tool_added)} ===")
    for n, d in tool_added[:30]:
        print(f"  {n:<20} {d:+d} tool box")

    print(f"\nimages that keep at least one tool box: {keep_tool_images}")
    gain = after_total[TOOL] - before_total[TOOL]
    print(f"net tool boxes change vs prefilled proposals: {gain:+d}")
    print(f"baseline tool training boxes before this session: 126")

    if flags:
        print(f"\n=== flagged for discussion ({len(flags)}) ===")
        for n, meta in flags.items():
            cur = counts(LBL / f"{Path(n).stem}.txt")
            print(f"  {n:<20} tool boxes now: {cur[TOOL]}   at {meta.get('at','?')}")

    (WS / "session_report.json").write_text(json.dumps(
        {"done": len(done), "flagged": flags, "excluded": sorted(excluded),
         "before": {CLASSES[i]: before_total[i] for i in range(len(CLASSES))},
         "after": {CLASSES[i]: after_total[i] for i in range(len(CLASSES))},
         "edited": [{"image": n, "before": b, "after": a} for n, b, a in edited],
         "tool_removed": [{"image": n, "delta": d} for n, d in tool_removed],
         "tool_added": [{"image": n, "delta": d} for n, d in tool_added],
         "images_with_tool": keep_tool_images},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n-> {WS / 'session_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
