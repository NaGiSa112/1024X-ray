"""Build the dataset for the large-backbone run: semi-supervised base + human-verified tool labels.

    python src/build_x_dataset.py

Why this composition.  A wider/deeper model has more capacity to overfit 5,023 images, so the
large-backbone experiment is paired with the largest clean training set available:

  * base: data/yolo_semi2 -- 5,023 unique training images plus 2,277 test2 images carrying
    ensemble pseudo-labels (7,300 total).  Note this is the UNIQUE base, not the 5,628-image
    oversampled copy, which would have double-counted the rare classes.
  * the 9 training images where a reviewer confirmed a tool that had no tool label get the
    confirmed box appended, so a correct label replaces a silent negative.
  * the 19 test2 images where a reviewer confirmed tool boxes get their `tool` lines REPLACED by
    the human boxes while the other seven classes keep the ensemble pseudo-labels (trained with
    tool-only labels, every bottle in those bags would be taught as background).
  * images the reviewer flagged as ambiguous are excluded, keeping the experiment interpretable.

Validation stays the same 489 images, so the resulting number is directly comparable with every
earlier single-model run.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from PIL import Image

ROOT = Path(r"E:\X光")
WS = ROOT / "runs" / "annotation" / "WORKSPACE"
BASE = ROOT / "data" / "yolo_semi2"
OUT = ROOT / "data" / "yolo_x_semi"
CLASSES = ["drinkbottle", "glassbottle", "knife", "laptop",
           "metalbottle", "pressuretank", "tool", "umbrella"]
TOOL = CLASSES.index("tool")


def lines(p: Path) -> list[str]:
    if not p.is_file():
        return []
    return [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def link(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        dst.write_bytes(src.read_bytes())


def main() -> int:
    flags = json.loads((WS / "flagged.json").read_text(encoding="utf-8")) \
        if (WS / "flagged.json").is_file() else {}
    excluded = {r["image"] for r in
                json.loads((WS / "exclude_from_training.json").read_text(encoding="utf-8"))} \
        if (WS / "exclude_from_training.json").is_file() else set()

    src_img = BASE / "images" / "train"
    src_lbl = BASE / "labels" / "train"
    out_img = OUT / "images" / "train"
    out_lbl = OUT / "labels" / "train"
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    # reviewer decisions, keyed by workspace stem (tr_00000 / t2_00007)
    corrected: dict[str, list[str]] = {}
    verified_tool: dict[str, list[str]] = {}
    for p in sorted((WS / "images").glob("*.jpg")):
        if p.name in excluded or p.name in flags:
            continue
        ws_lines = lines(WS / "labels" / f"{p.stem}.txt")
        tool_lines = [ln for ln in ws_lines if int(float(ln.split()[0])) == TOOL]
        if not tool_lines:
            continue
        if p.name.startswith("tr_"):
            corrected[p.stem[3:]] = tool_lines
        elif p.name.startswith("t2_"):
            verified_tool[p.stem] = tool_lines      # semi2 already uses the t2_ prefix

    stats = {"images": 0, "corrected": 0, "tool_overridden": 0}
    for img in sorted(src_img.glob("*.jpg")):
        stem = img.stem
        link(img, out_img / img.name)
        base_lines = lines(src_lbl / f"{stem}.txt")
        if stem in verified_tool:
            kept = [ln for ln in base_lines if int(float(ln.split()[0])) != TOOL]
            base_lines = kept + verified_tool[stem]
            stats["tool_overridden"] += 1
        elif stem in corrected:
            base_lines = base_lines + corrected[stem]
            stats["corrected"] += 1
        (out_lbl / f"{stem}.txt").write_text(
            "\n".join(base_lines) + ("\n" if base_lines else ""), encoding="utf-8")
        stats["images"] += 1

    yaml_lines = [f"path: {OUT.as_posix()}",
                  f"train: {out_img.as_posix()}",
                  f"val: {(BASE / 'images' / 'val').as_posix()}",
                  "nc: 8", "names:"]
    yaml_lines += [f"  {i}: {n}" for i, n in enumerate(CLASSES)]
    (OUT / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    tool_total = 0
    for f in out_lbl.glob("*.txt"):
        tool_total += sum(1 for ln in f.read_text(encoding="utf-8").splitlines()
                          if ln.strip() and int(float(ln.split()[0])) == TOOL)
    print(f"output: {OUT}")
    print(f"  train images      : {stats['images']}")
    print(f"  tool overridden   : {stats['tool_overridden']} (human boxes replace pseudo)")
    print(f"  corrected labels  : {stats['corrected']}")
    print(f"  tool boxes total  : {tool_total}")
    (OUT / "build_meta.json").write_text(json.dumps({**stats, "tool_boxes": tool_total},
                                                    indent=2), encoding="utf-8")
    print(f"-> {OUT / 'data.yaml'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
