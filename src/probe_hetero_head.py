"""Probe a heterogeneous checkpoint's structure so its head can be swapped safely.

    python src/probe_hetero_head.py --model HR
    python src/probe_hetero_head.py --model NextYOLO

Why: `parse_model` cannot rebuild these models (it has no channel rules for the fork's
custom modules), so train_hetero.py swaps the last module for a fresh 8-class Detect
head instead of letting ultralytics re-parse the yaml.  That swap needs the head's input
channels, and this project's heads do not always expose `.ch` directly, so print exactly
what the last few modules are before deciding how to replace them.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(r"E:\X光")
sys.path.insert(0, str(ROOT / "src"))

MODELS = {
    "HR": "hr_eds1.pt",
    "LIM": "lim_eds1.pt",
    "DOAM": "doam_eds1.pt",
    "NextYOLO": "nextvit_yolov8_eds1.pt",
    "NextRTDETR": "nextvit_rtdetr.pt",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    args = ap.parse_args()

    import extract_fork_modules as E
    E.build_patcher()
    from ultralytics import YOLO

    m = YOLO(str(ROOT / "weights" / MODELS[args.model]))
    core = m.model
    print(f"model {args.model}: type={type(core).__name__} nc={getattr(core, 'nc', '?')} "
          f"modules={len(core.model)}")

    for i in range(max(0, len(core.model) - 4), len(core.model)):
        mod = core.model[i]
        ch = getattr(mod, "ch", None)
        print(f"  [{i:2d}] {type(mod).__name__:<16} ch={ch}")

    head = core.model[-1]
    print(f"\nhead type: {type(head).__name__}")
    print(f"head.ch: {getattr(head, 'ch', None)}")
    print(f"head attrs: {[a for a in dir(head) if not a.startswith('_')][:20]}")

    if isinstance(core.yaml, dict):
        head_cfg = core.yaml.get("head", [])
        print(f"\nyaml head tail: {head_cfg[-3:]}")
        # the channels of each head input are recoverable from the yaml from-entries plus
        # the width multipliers, which is too fiddly to reimplement -- report instead.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
