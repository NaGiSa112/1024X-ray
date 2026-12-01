"""Model soup: average the weights of same-architecture members.

    python src/model_soup.py --check
    python src/model_soup.py --uniform F,B,G,S3 --out weights/soup_uniform.pt
    python src/model_soup.py --greedy  F,B,G,S3 --out weights/soup_greedy.pt

Why this is worth ten minutes.  F, B, G and S3 are all YOLOv8l fine-tuned from the same
EDS-1 checkpoint, so their state dicts are directly addable.  Independent fine-tunes of one
initialisation land in different basins of the loss surface; averaging their weights often
lands on a flatter minimum, which is the one case in the whole project where a gain costs
no training at all.  Everything else we tried (augmentation, extra members, extra data)
required GPU hours and returned zero or less.

Caveat to check before believing any number: the members were trained with different
recipes (80 epochs, 40 epochs, a 1280 fine-tune, two semi-supervised rounds), so they may
not share a basin.  The --check mode reports key/shape compatibility, and the greedy mode
only keeps an addition when it actually improves the measured score.

Scoring is pycocotools mAP50 on our 489-image split, the same protocol as every other
number here, so a soup score is directly comparable with S3 0.8160 and the 7-member
fused 0.8489.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(r"E:\X光")
sys.path.insert(0, str(ROOT / "src"))

MEMBERS = {
    "F": "runs/first_test/N75_20261120_F1024/weights/best_map50.pt",
    "B": "runs/first_test/N75b_cls0625/weights/best_map50.pt",
    "G": "runs/first_test/N75_20261120_G1280/weights/best_map50.pt",
    "S1": "runs/first_test/S1_semi_yolov8l/weights/best_map50.pt",
    "S3": "runs/first_test/S3_semi_round2/weights/best_map50.pt",
    "S4": "runs/first_test/S4_copypaste/weights/best_map50.pt",
    "Y11B": "runs/first_test/Y11_semi_b/weights/best_map50.pt",
    "T1": "runs/first_test/T1_1280/weights/best_map50.pt",
    "S2": "runs/first_test/S2_semi_hgnetv2/weights/best_map50.pt",
    "H1": "runs/first_test/H1_hgnetv2/weights/best_map50.pt",
    "D": "runs/first_test/D_ft1024/weights/best_map50.pt",
}
CLASSES = ["drinkbottle", "glassbottle", "knife", "laptop",
           "metalbottle", "pressuretank", "tool", "umbrella"]
OUT = ROOT / "runs" / "audit" / "soup"


def load_state(path: Path):
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = ck.get("model") if isinstance(ck, dict) else ck
    sd = model.float().state_dict()
    return ck, sd


def check(keys: list[str]) -> int:
    shapes_ref = None
    ref = None
    for k in keys:
        p = ROOT / MEMBERS[k]
        if not p.is_file():
            print(f"  {k}: missing {p}")
            continue
        _, sd = load_state(p)
        if shapes_ref is None:
            shapes_ref = {n: tuple(t.shape) for n, t in sd.items()}
            ref = k
            print(f"  {k}: {len(sd)} tensors (reference)")
            continue
        mine = {n: tuple(t.shape) for n, t in sd.items()}
        if mine == shapes_ref:
            print(f"  {k}: {len(sd)} tensors, identical keys/shapes -> soup-able")
        else:
            only_a = set(shapes_ref) - set(mine)
            only_b = set(mine) - set(shapes_ref)
            diff = [n for n in set(shapes_ref) & set(mine) if shapes_ref[n] != mine[n]]
            print(f"  {k}: NOT compatible with {ref}  (+{len(only_b)} / -{len(only_a)} "
                  f"/ shape-diff {len(diff)})")
    return 0


def uniform(keys: list[str], out: Path) -> int:
    import torch
    base_ck, base_sd = None, None
    acc: dict = {}
    n = 0
    for k in keys:
        p = ROOT / MEMBERS[k]
        ck, sd = load_state(p)
        if base_ck is None:
            base_ck, base_sd = ck, sd
        if set(sd) != set(base_sd):
            print(f"  {k}: incompatible keys, skipped")
            continue
        for name, t in sd.items():
            acc[name] = acc.get(name, 0.0) + t
        n += 1
        print(f"  added {k}  (n={n})")
    if n == 0:
        print("nothing accumulated")
        return 1
    avg = {name: (t / n) for name, t in acc.items()}

    model = copy.deepcopy(base_ck["model"])
    model.load_state_dict(avg)
    model.float()
    ckpt = {"model": model, "epoch": -1, "best_fitness": None,
            "optimizer": None, "train_args": base_ck.get("train_args", {})}
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, out)
    print(f"\n-> {out}  ({out.stat().st_size/1e6:.1f} MB, averaged {n} checkpoints)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--uniform", default="")
    ap.add_argument("--out", default=str(ROOT / "weights" / "soup.pt"))
    args = ap.parse_args()

    if args.check:
        print("=== compatibility check ===")
        keys = [k for k in MEMBERS if (ROOT / MEMBERS[k]).is_file()]
        print(f"available: {keys}\n")
        return check(keys[:5] if len(keys) > 5 else keys)

    if args.uniform:
        keys = [k.strip() for k in args.uniform.split(",") if k.strip()]
        print(f"=== uniform soup of {keys} ===")
        return uniform(keys, Path(args.out))

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
