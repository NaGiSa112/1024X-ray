"""Build a training set that uses the human-verified tool annotations.

    python src/build_tool_hard_dataset.py

Three label sources are combined, each chosen to avoid a specific failure:

1. Base training set (5,628 images) stays as-is, EXCEPT the 20 images where the reviewer
   confirmed a tool that the annotation had missed.  Those get their ground-truth boxes plus
   the confirmed tool box, so the model finally sees a correct label instead of a silent
   negative.

2. The 32 test2 images the reviewer confirmed.  Their tool boxes are human-verified, but the
   images also contain other objects.  Training them with tool-only labels would teach the
   model that every bottle in those bags is background, so the other seven classes are filled
   from the current fused submission (confidence >= 0.20) -- the same pseudo-labelling rule the
   semi-supervised rounds already use.  The tool slot is then OVERWRITTEN with the verified
   boxes, so human labels always win over the model's.

3. Flagged images are excluded from this round: they still carry the reviewer's best guess, but
   the class boundary there is exactly what we have not settled yet, so leaving them out keeps
   the experiment interpretable.

Images are hard-linked; only label files are written.  Validation stays the same 489 images so
the number is comparable with every earlier run.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
from pathlib import Path

ROOT = Path(r"E:\X光")
WS = ROOT / "runs" / "annotation" / "WORKSPACE"
BASE = ROOT / "data" / "yolo_night75b"
TEST2 = ROOT / "data" / "test2"
SUBMISSION = ROOT / "results_test2_submit_soup.json"
OUT = ROOT / "data" / "yolo_tool_hard"
CLASSES = ["drinkbottle", "glassbottle", "knife", "laptop",
           "metalbottle", "pressuretank", "tool", "umbrella"]
TOOL = CLASSES.index("tool")
TOOL_SLOT = 1                       # official submission slot order
PSEUDO_CONF = 0.20


def read_lines(p: Path) -> list[str]:
    if not p.is_file():
        return []
    return [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        dst.write_bytes(src.read_bytes())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--include-flagged", action="store_true")
    args = ap.parse_args()

    flags = json.loads((WS / "flagged.json").read_text(encoding="utf-8")) \
        if (WS / "flagged.json").is_file() else {}
    excluded = {r["image"] for r in json.loads((WS / "exclude_from_training.json").read_text(encoding="utf-8"))} \
        if (WS / "exclude_from_training.json").is_file() else set()

    out_img = OUT / "images" / "train"
    out_lbl = OUT / "labels" / "train"
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    # ---- 1. base images, with the reviewed label corrections
    stats = collections.Counter()
    corrected = {}
    for p in sorted((WS / "images").glob("tr_*.jpg")):
        if p.name in excluded:
            continue
        # the workspace name carries a pool prefix (tr_01234); the base dataset uses the bare
        # stem (01234).  Using p.stem directly silently matched nothing.
        if p.name in flags and not args.include_flagged:
            stats["skipped_flagged"] += 1
            continue
        raw = p.stem[3:] if p.stem[:3] in ("tr_", "t2_") else p.stem
        ws_lines = read_lines(WS / "labels" / f"{p.stem}.txt")
        has_tool = any(int(float(ln.split()[0])) == TOOL for ln in ws_lines)
        if has_tool:
            corrected[raw] = ws_lines

    for img in sorted((BASE / "images" / "train").glob("*.jpg")):
        link_or_copy(img, out_img / img.name)
        stem = img.stem
        lines = corrected.get(stem) or read_lines(BASE / "labels" / "train" / f"{stem}.txt")
        if stem in corrected:
            stats["corrected_train"] += 1
        (out_lbl / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""),
                                             encoding="utf-8")

    # ---- 2. verified test2 images: pseudo-label everything, override tool
    entries = json.loads(SUBMISSION.read_text(encoding="utf-8"))
    test2_files = sorted(TEST2.glob("*.jpg"))
    index_of = {p.name: i for i, p in enumerate(test2_files)}

    added = 0
    for p in sorted((WS / "images").glob("t2_*.jpg")):
        if p.name in excluded:
            continue
        if p.name in flags and not args.include_flagged:
            stats["skipped_flagged"] += 1
            continue
        ws_lines = read_lines(WS / "labels" / f"{p.stem}.txt")
        tool_lines = [ln for ln in ws_lines if int(float(ln.split()[0])) == TOOL]
        if not tool_lines:
            continue                                  # reviewer decided: no tool here
        raw_name = p.name[3:]                         # strip the t2_ prefix
        idx = index_of.get(raw_name)
        if idx is None or idx >= len(entries):
            stats["skipped_missing"] += 1
            continue
        pseudo = []
        for slot, name in enumerate(["knife", "tool", "glassbottle", "drinkbottle",
                                     "metalbottle", "laptop", "umbrella", "pressuretank"]):
            if name == "tool":
                continue                              # human labels replace this slot
            for box in entries[idx][slot]:
                if box[4] >= PSEUDO_CONF:
                    pseudo.append((name, box))
        from PIL import Image
        with Image.open(p) as im:
            W, H = im.size
        lines = []
        for name, (x1, y1, x2, y2, sc) in pseudo:
            ci = CLASSES.index(name)
            cx, cy = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H
            lines.append(f"{ci} {cx:.6f} {cy:.6f} {(x2-x1)/W:.6f} {(y2-y1)/H:.6f}")
        lines.extend(tool_lines)
        # name collision guard: test2 and train share 5-digit names
        out_name = f"t2v_{raw_name}"
        link_or_copy(p, out_img / out_name)
        (out_lbl / f"t2v_{Path(raw_name).stem}.txt").write_text(
            "\n".join(lines) + "\n", encoding="utf-8")
        added += 1
        stats["added_test2"] += 1

    yaml_lines = [f"path: {OUT.as_posix()}",
                  f"train: {(out_img).as_posix()}",
                  f"val: {(BASE / 'images' / 'val').as_posix()}",
                  "nc: 8", "names:"]
    yaml_lines += [f"  {i}: {n}" for i, n in enumerate(CLASSES)]
    (OUT / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    n_train = len(list(out_img.glob("*.jpg")))
    print(f"output: {OUT}")
    print(f"  train images: {n_train} (base 5628 + {added} verified test2)")
    print(f"  corrected label files: {stats['corrected_train']}")
    print(f"  skipped flagged: {stats['skipped_flagged']}   skipped missing: {stats['skipped_missing']}")
    tool_total = 0
    for f in out_lbl.glob("*.txt"):
        tool_total += sum(1 for ln in f.read_text(encoding="utf-8").splitlines()
                          if ln.strip() and int(float(ln.split()[0])) == TOOL)
    print(f"  tool boxes in training labels: {tool_total}  (was 126)")
    (OUT / "build_meta.json").write_text(json.dumps(
        {"images": n_train, "added_test2": added,
         "corrected": stats["corrected_train"], "tool_boxes": tool_total,
         "pseudo_conf": PSEUDO_CONF, "include_flagged": args.include_flagged},
        indent=2), encoding="utf-8")
    print(f"-> {OUT / 'data.yaml'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
