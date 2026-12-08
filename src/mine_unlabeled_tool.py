"""Mine training images where the model finds a tool that has no tool label (batch 2).

    python src/mine_unlabeled_tool.py --conf 0.30 --max-images 150

Why this is the highest-value annotation source.  `tool` has 126 labelled boxes in 97 of the
5,628 training images.  If the supervised model still predicts a confident tool box in an
image whose label file contains no tool at all, two things are possible:

  * the annotation missed the object  -> this batch converts it into a real label
  * the model is hallucinating        -> the human rejects it, which also documents the
                                         model's false-positive rate for that class

Either outcome is information we do not currently have.  Unlike test2 pseudo-labels, these
images are already part of the supervised set, so a confirmed box directly corrects the
training distribution rather than adding a separate domain.

Outputs (runs/annotation/tool_round2/):
  images/         candidate training images (hard-linked)
  labels/         existing ground-truth labels PLUS the proposed tool box (class 6), so a
                  labeler shows full context and the reviewer only accepts or deletes the
                  new box
  candidates.json per image: proposal box, confidence, and how many GT boxes it already has
  sheet_*.png     crop contact sheet for triage without a labeler
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(r"E:\X光")
IMG = ROOT / "data" / "yolo" / "images" / "train"
LBL = ROOT / "data" / "yolo" / "labels" / "train"
OUT = ROOT / "runs" / "annotation" / "tool_round2"
TOOL_CLASS = 6
CLASSES = ["drinkbottle", "glassbottle", "knife", "laptop",
           "metalbottle", "pressuretank", "tool", "umbrella"]


def font(size: int = 12):
    for name in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:  # noqa: BLE001
            continue
    return ImageFont.load_default()


def read_gt(stem: str, W: int, H: int):
    out = []
    p = LBL / f"{stem}.txt"
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        q = line.split()
        ci = int(float(q[0]))
        cx, cy, bw, bh = map(float, q[1:5])
        out.append((ci, (cx - bw / 2) * W, (cy - bh / 2) * H,
                    (cx + bw / 2) * W, (cy + bh / 2) * H))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT / "weights" / "soup_S1S3T1.pt"))
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.30)
    ap.add_argument("--max-images", type=int, default=150)
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    from ultralytics import YOLO

    files = sorted(IMG.glob("*.jpg"))
    print(f"scanning {len(files)} training images with {Path(args.weights).name} "
          f"@{args.imgsz}, tool conf >= {args.conf}")
    model = YOLO(args.weights)
    names = list(model.names.values()) if isinstance(model.names, dict) else list(model.names)
    if "tool" not in names:
        print(f"model has no 'tool' class: {names}")
        return 1
    tool_idx = names.index("tool")

    found = []
    for start in range(0, len(files), args.batch):
        chunk = files[start: start + args.batch]
        with contextlib.redirect_stdout(io.StringIO()):
            res = model.predict([str(p) for p in chunk], imgsz=args.imgsz, conf=args.conf / 2,
                                iou=0.7, max_det=300, verbose=False, device=0)
        for p, r in zip(chunk, res):
            if r.boxes is None or len(r.boxes) == 0:
                continue
            with Image.open(p) as im:
                W, H = im.size
            gt = read_gt(p.stem, W, H)
            have_tool = any(c == TOOL_CLASS for c, *_ in gt)
            b = r.boxes.xyxy.cpu().numpy()
            s = r.boxes.conf.cpu().numpy()
            c = r.boxes.cls.cpu().numpy().astype(int)
            best = None
            for box, sc, ci in zip(b, s, c):
                if ci != tool_idx or sc < args.conf:
                    continue
                # ignore proposals that overlap an existing tool label
                if have_tool:
                    continue
                if best is None or sc > best[4]:
                    best = (float(box[0]), float(box[1]), float(box[2]), float(box[3]), float(sc))
            if best:
                found.append({"stem": p.stem, "box": [round(v, 1) for v in best],
                              "n_gt": len(gt), "gt_classes": sorted({CLASSES[cc] for cc, *_ in gt})})
        if start % (args.batch * 70) == 0:
            print(f"  {start + len(chunk)}/{len(files)}", flush=True)

    found.sort(key=lambda r: -r["box"][4])
    found = found[: args.max_images]
    print(f"\nimages with a confident tool proposal but no tool label: {len(found)}")

    img_dir, lbl_dir = OUT / "images", OUT / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    f = font(12)
    tiles = []
    for rec in found:
        src = IMG / f"{rec['stem']}.jpg"
        if not src.is_file():
            continue
        dst = img_dir / src.name
        if not dst.exists():
            try:
                os.link(src, dst)
            except OSError:
                dst.write_bytes(src.read_bytes())
        with Image.open(src) as im:
            im = im.convert("RGB")
            W, H = im.size
        # keep every existing GT box and append the proposal
        lines = []
        for ci, x1, y1, x2, y2 in read_gt(rec["stem"], W, H):
            cx, cy = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H
            lines.append(f"{ci} {cx:.6f} {cy:.6f} {(x2-x1)/W:.6f} {(y2-y1)/H:.6f}")
        x1, y1, x2, y2, sc = rec["box"]
        cx, cy = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H
        lines.append(f"{TOOL_CLASS} {cx:.6f} {cy:.6f} {(x2-x1)/W:.6f} {(y2-y1)/H:.6f}")
        (lbl_dir / f"{rec['stem']}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

        pad = 18
        area = (max(0, int(x1) - pad), max(0, int(y1) - pad),
                min(W, int(x2) + pad), min(H, int(y2) + pad))
        if area[2] - area[0] >= 20 and area[3] - area[1] >= 20:
            crop = im.crop(area).resize((160, 160), Image.LANCZOS)
            d = ImageDraw.Draw(crop)
            d.rectangle([0, 0, 159, 159], outline=(80, 255, 160), width=2)
            d.text((3, 2), f"{rec['stem']} {sc:.2f}", fill=(255, 255, 255), font=f)
            tiles.append(crop)

    cols, per_sheet = 8, 80
    for si in range(0, len(tiles), per_sheet):
        chunk = tiles[si: si + per_sheet]
        rows = (len(chunk) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * 160, rows * 172), (18, 18, 18))
        for i, t in enumerate(chunk):
            r, cc = divmod(i, cols)
            sheet.paste(t, (cc * 160, r * 172))
        p = OUT / f"sheet_{si // per_sheet + 1:02d}.png"
        sheet.save(p)
        print(f"  -> {p}")

    (OUT / "candidates.json").write_text(json.dumps(
        {"weights": args.weights, "imgsz": args.imgsz, "conf": args.conf,
         "tool_class": TOOL_CLASS, "images": found}, indent=2), encoding="utf-8")
    print(f"\n-> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
