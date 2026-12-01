"""Write a data.yaml safely, including non-ASCII paths.

    python src/make_dataset_yaml.py --base yolo_night75b --extra yolo_hard --out data/yolo_hard

Why this exists: the same yaml written from a PowerShell here-string corrupted the
Chinese path -- `E:\\X光` reached ultralytics as `E:\\X鍏?` because PowerShell 5.1 read the
BOM-less script as ANSI.  Python reads and writes UTF-8 correctly, so generating the
file here removes the whole class of bug.
"""

from __future__ import annotations

import argparse
from pathlib import Path

CLASSES = ["drinkbottle", "glassbottle", "knife", "laptop",
           "metalbottle", "pressuretank", "tool", "umbrella"]
ROOT = Path(r"E:\X光")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="yolo_night75b", help="dataset providing train+val")
    ap.add_argument("--extra", default="", help="extra dataset whose images/train is appended")
    ap.add_argument("--out", required=True, help="dataset directory to write data.yaml into")
    args = ap.parse_args()

    base = ROOT / "data" / args.base
    out_dir = ROOT / "data" / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    train = [str((base / "images" / "train").as_posix())]
    if args.extra:
        extra = ROOT / "data" / args.extra / "images" / "train"
        if not extra.is_dir():
            print(f"extra train dir not found: {extra}")
            return 1
        train.append(str(extra.as_posix()))
    val = (base / "images" / "val").as_posix()

    lines = [f"path: {out_dir.as_posix()}", "train:"]
    lines += [f"  - {t}" for t in train]
    lines.append(f"val: {val}")
    lines.append("nc: 8")
    lines.append("names:")
    lines += [f"  {i}: {c}" for i, c in enumerate(CLASSES)]
    text = "\n".join(lines) + "\n"

    path = out_dir / "data.yaml"
    path.write_text(text, encoding="utf-8")
    print(text)
    print(f"-> {path}")

    # verify by round-trip through ultralytics' own resolver
    try:
        import contextlib
        import io

        from ultralytics.data.utils import check_det_dataset
        with contextlib.redirect_stdout(io.StringIO()):
            d = check_det_dataset(str(path))
        print(f"verified: {d['nc']} classes, train entries "
              f"{len(d['train']) if isinstance(d['train'], list) else 1}, "
              f"val {d['val']}")
    except Exception as exc:  # noqa: BLE001
        print(f"verify FAILED: {type(exc).__name__}: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
