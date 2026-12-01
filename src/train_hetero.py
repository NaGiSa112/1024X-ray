"""Fine-tune the fork's heterogeneous architectures on our 8 competition classes.

    python src/train_hetero.py --model DOAM --epochs 20
    python src/train_hetero.py --model HR --epochs 20 --name HR_ft

Why fine-tuning is required (not optional).  The five models in the jgen fork are
pretrained on the EDS dataset, whose 10 class names only partly match ours:

    EDS: plasticbottle glassbottle knife laptop umbrella scissor pressure device powerbank lighter
    ours: drinkbottle   glassbottle knife laptop umbrella   tool   pressuretank  -       -      -

Used raw they score 0.25 on our metric because six of our classes never appear in their
output.  That is exactly the situation H1 was in: hgnetv2_eds1.pt is also an EDS model,
and it only became useful after fine-tuning on our labels (single 0.7566, fusion +1.15).

What is being tested.  The 2026-11-30 overnight run separated architecture novelty from
domain pretraining:

    H1 (HGNetV2 backbone, EDS pretrained)  0.7566 -> fusion +1.15
    YOLO11l (C3k2/C2PSA, COCO pretrained)  0.7455 -> fusion -1.15

So a useful member needs BOTH.  These five have both by construction: each changes the
neck (HR, LIM), adds a de-occlusion attention module (DOAM), or replaces the backbone
with NextViT, while keeping the EDS pretraining.

Technical note: the fork's custom modules are injected into `ultralytics.nn.modules` by
`extract_fork_modules.build_patcher()` BEFORE the checkpoint is unpickled, and this must
happen in the training process itself, which is why this wrapper exists instead of a
plain `yolo train` call.  The head is rebuilt for nc=8 by ultralytics, so the EDS
classification layers are discarded while the backbone/neck weights transfer.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(r"E:\X光")
sys.path.insert(0, str(ROOT / "src"))

NUM_CLASSES = 8
CLASS_NAMES = ["drinkbottle", "glassbottle", "knife", "laptop",
               "metalbottle", "pressuretank", "tool", "umbrella"]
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
    ap.add_argument("--data", default=str(ROOT / "data" / "yolo_night75b" / "data.yaml"))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--lr0", type=float, default=0.0008)
    ap.add_argument("--name", default="")
    ap.add_argument("--cls", type=float, default=0.625)
    ap.add_argument("--box", type=float, default=7.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    import extract_fork_modules as E
    injected = E.build_patcher()
    print(f"patched: {injected}", flush=True)

    from ultralytics import YOLO

    wpath = ROOT / "weights" / MODELS[args.model]
    if not wpath.is_file():
        print(f"missing weight {wpath}")
        return 1
    name = args.name or f"X_{args.model}"
    model = YOLO(str(wpath))
    print(f"loaded {args.model} from {wpath.name}", flush=True)

    # Replace the detection head in place instead of letting ultralytics rebuild the
    # model from its yaml.  Rebuilding calls parse_model, which does not know the
    # channel rules of the fork's custom modules (UpsampleAdd concatenates two
    # feature maps, LIM_DFPN/DOAM rewarp channels), so the new head receives wrong
    # input channel counts and the first forward pass dies with a 3-vs-1024 mismatch.
    # Matching nc up front means ultralytics sees no reason to re-parse.
    # target class count comes from the dataset, not a constant: the EDS-remapped
    # dataset keeps 10 classes so ultralytics finds nc unchanged and never rebuilds the
    # model from yaml (rebuilding is what fails, see the note above).
    import yaml as _yaml
    with open(args.data, encoding="utf-8") as fh:
        _ds = _yaml.safe_load(fh)
    target_nc = int(_ds["nc"])
    target_names = [_ds["names"][i] for i in range(target_nc)] if isinstance(_ds["names"], dict) \
        else list(_ds["names"])
    core = model.model
    old_nc = int(getattr(core, "nc", 0))
    if old_nc == target_nc:
        print(f"nc already {target_nc}; no head rebuild needed", flush=True)
    if old_nc != target_nc:
        head = core.model[-1]

        def head_in_channels(h) -> tuple:
            """Input channels of a Detect head.

            ultralytics 8.4 does not keep `.ch` on Detect, so read the first conv of
            each prediction branch instead (cv2 = box branch, one per feature level).
            """
            known = getattr(h, "ch", None)
            if known:
                return tuple(int(c) for c in known)
            out = []
            branches = getattr(h, "cv2", None)
            if branches is None:
                return ()
            for branch in branches:
                found = None
                for mod in branch.modules():
                    conv = getattr(mod, "conv", None)
                    in_ch = getattr(conv, "in_channels", None)
                    if in_ch is not None:
                        found = int(in_ch)
                        break
                if found is None:
                    return ()
                out.append(found)
            return tuple(out)

        ch = head_in_channels(head)
        if not ch:
            print(f"cannot replace head: unknown input channels (nc {old_nc}, "
                  f"head {type(head).__name__})")
            return 1
        from ultralytics.nn.modules import Detect
        new_head = Detect(nc=target_nc, ch=ch)
        core.model[-1] = new_head
        core.nc = target_nc
        core.names = {i: n for i, n in enumerate(target_names)}
        model.model = core
        # do NOT put "nc" into model.overrides: YOLO.train() validates overrides as
        # training arguments and rejects "nc" as unknown.  core.nc is what the trainer
        # compares against the dataset's nc, so setting it above is sufficient.
        print(f"head replaced: nc {old_nc} -> {target_nc}, ch={ch}", flush=True)

    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        lr0=args.lr0,
        cls=args.cls,
        box=args.box,
        scale=0.3,
        mosaic=0.5,
        mixup=0.05,
        flipud=0.5,
        close_mosaic=6,
        warmup_epochs=2,
        workers=args.workers,
        seed=args.seed,
        project=str(ROOT / "runs" / "first_test"),
        name=name,
        exist_ok=False,
        pretrained=False,      # weights already loaded; do not re-download
        verbose=True,
        plots=False,
    )
    best = ROOT / "runs" / "first_test" / name / "weights" / "best.pt"
    print(f"best checkpoint: {best}  exists={best.is_file()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
