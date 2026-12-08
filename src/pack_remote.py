"""Pack the training set into one tarball laid out for the cloud box.

    python src/pack_remote.py

Uploading 7,300 small JPEGs over SFTP would spend most of its time on per-file round trips, so
everything is packed into a single tar (no compression: the payload is already JPEG) and extracted
on the other side.

Layout produced inside the tarball, with paths valid on Linux:

    xray/
      data.yaml          path: /root/xray ...
      images/train/*.jpg   images/val/*.jpg
      labels/train/*.txt   labels/val/*.txt

The validation split is the same 489 images, so a score produced on the cloud box is directly
comparable with the local numbers.
"""

from __future__ import annotations

import tarfile
from pathlib import Path

ROOT = Path(r"E:\X光")
TRAIN_IMG = ROOT / "data" / "yolo_x_semi" / "images" / "train"
TRAIN_LBL = ROOT / "data" / "yolo_x_semi" / "labels" / "train"
VAL_IMG = ROOT / "data" / "yolo_semi2" / "images" / "val"
VAL_LBL = ROOT / "data" / "yolo_semi2" / "labels" / "val"
OUT = ROOT / ".tmp" / "xray_data.tar"
CLASSES = ["drinkbottle", "glassbottle", "knife", "laptop",
           "metalbottle", "pressuretank", "tool", "umbrella"]

YAML = """path: /root/xray
train: /root/xray/images/train
val: /root/xray/images/val
nc: 8
names:
""" + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES))


def add_dir(tf: tarfile.TarFile, src: Path, arc: str, pattern: str) -> int:
    n = 0
    for p in sorted(src.glob(pattern)):
        tf.add(p, arcname=f"{arc}/{p.name}")
        n += 1
    return n


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    print(f"packing -> {OUT}")
    counts = {}
    with tarfile.open(OUT, "w") as tf:
        counts["images/train"] = add_dir(tf, TRAIN_IMG, "xray/images/train", "*.jpg")
        counts["labels/train"] = add_dir(tf, TRAIN_LBL, "xray/labels/train", "*.txt")
        counts["images/val"] = add_dir(tf, VAL_IMG, "xray/images/val", "*.jpg")
        counts["labels/val"] = add_dir(tf, VAL_LBL, "xray/labels/val", "*.txt")
        info = tarfile.TarInfo("xray/data.yaml")
        data = YAML.encode("utf-8")
        info.size = len(data)
        import io
        tf.addfile(info, io.BytesIO(data))
    for k, v in counts.items():
        print(f"  {k:<15}{v:>6} files")
    print(f"  tarball size: {OUT.stat().st_size/1024/1024:.0f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
