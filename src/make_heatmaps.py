"""Two heatmap figures: per-class AP across configurations, and per-class spatial density.

    python src/make_heatmaps.py

Figure 1 (fig_ap_heatmap.png)
    rows = the 8 classes, columns = configurations, cell = AP@0.5, annotated with the value.
    This is the fastest way to see which configuration is strong where, and it makes the project's
    central fact visible: the fusion is at or above the best single model on almost every class, so
    adding another single model cannot help.

Figure 2 (fig_spatial_heatmap.png)
    one panel per class: where objects of that class sit inside the frame, from all 13,464 training
    boxes.  Normalised coordinates, so images of different sizes are comparable.  The point is not
    decoration -- placement differs sharply by class (bottles stand in rows, knives lie along edges),
    which is exactly the kind of prior a detector cannot learn from COCO.

English labels only: the default matplotlib font has no CJK glyphs, so Chinese would render as boxes.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(r"E:\X光")
OUT = ROOT / "runs" / "audit" / "heatmaps"
CLASSES = ["drinkbottle", "glassbottle", "knife", "laptop",
           "metalbottle", "pressuretank", "tool", "umbrella"]

# configurations to show, in a deliberate order: strongest single first, then members, then fusions
SINGLE_FILE = ROOT / "runs" / "audit" / "hetero_eval" / "custom_singles.json"
ENS_DIR = ROOT / "runs" / "audit" / "ensemble"
DUAL_DIR = ROOT / "runs" / "audit" / "dual_gt"

ENSEMBLES = [
    ("v3+Soup (submitted)", "20261201_152153_F-B-H1-D-G-S2-SOUP"),
    ("v3+Soup+XD", "20261208_145430_F-B-H1-D-G-XD-S2-SOUP"),
    ("v3+Soup+XD40", "20261208_184444_F-B-H1-D-G-XD40-S2-SOUP"),
    ("v3+Soup+P2", "20261209_043710_F-B-H1-D-G-P2-S2-SOUP"),
]


def load_singles() -> dict[str, dict[str, float]]:
    """{label: per_class dict} for the single models worth showing."""
    if not SINGLE_FILE.is_file():
        return {}
    rows = json.loads(SINGLE_FILE.read_text(encoding="utf-8"))
    keep = {}
    for r in rows:
        name = str(r.get("model", ""))
        pc = r.get("per_class") or {}
        if not pc or "smoke" in name:
            continue
        keep[f"{name}@{r.get('imgsz')}"] = pc
    return keep


def load_ensembles() -> dict[str, dict[str, float]]:
    out = {}
    for label, d in ENSEMBLES:
        f = ENS_DIR / d / "metrics.json"
        if not f.is_file():
            continue
        m = json.loads(f.read_text(encoding="utf-8"))
        bf = m.get("best_fused") or {}
        pc = bf.get("per_class") or {}
        if pc:
            out[label] = pc
    return out


def load_soup() -> dict[str, dict[str, float]]:
    """The soup and the densified models come from the dual-GT files."""
    out = {}
    for tag, file in (("XD_dense (densified)", "XD_dense_1024.json"),
                      ("XD_dense40 (densified)", "XD40_1024.json"),
                      ("P2_eds (P2 head)", "P2_eds_1024.json")):
        f = DUAL_DIR / file
        if f.is_file():
            d = json.loads(f.read_text(encoding="utf-8"))
            out[tag] = d["val_orig"]
    return out


def pick_columns(singles: dict, ensembles: dict, soups: dict) -> list[tuple[str, dict]]:
    """Choose a readable subset: best soup, best few singles, and the fusions."""
    cols: list[tuple[str, dict]] = []
    # strongest single model per the records
    priority_singles = ["soup_S1S3T1_tta@1280", "soup_S1S3T1_chk@1280", "soup_S1S3T1_1280@1280"]
    for key in priority_singles:
        if key in singles:
            cols.append(("SOUP (S1+S3+T1)", singles[key]))
            break
    for tag, pc in soups.items():
        cols.append((tag, pc))
    for label, pc in ensembles.items():
        cols.append((label, pc))
    return cols


def fig_ap_heatmap(cols: list[tuple[str, dict]], path: Path) -> None:
    names = [c[0] for c in cols]
    mat = np.full((len(CLASSES), len(cols)), np.nan)
    for j, (_, pc) in enumerate(cols):
        for i, cls in enumerate(CLASSES):
            v = pc.get(cls, np.nan)
            mat[i, j] = v
    fig, ax = plt.subplots(figsize=(max(7, 1.35 * len(cols) + 3), 6.2))
    im = ax.imshow(mat, cmap="RdYlGn", vmin=0.45, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(names, rotation=38, ha="right", fontsize=9)
    ax.set_yticks(range(len(CLASSES)))
    ax.set_yticklabels(CLASSES, fontsize=10)
    for i in range(len(CLASSES)):
        for j in range(len(cols)):
            v = mat[i, j]
            if np.isnan(v):
                continue
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8,
                    color="black" if 0.55 < v < 0.9 else "white")
    # mark the per-row best so the "which config wins this class" answer is immediate
    for i in range(len(CLASSES)):
        row = mat[i]
        if np.all(np.isnan(row)):
            continue
        j = int(np.nanargmax(row))
        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, lw=2.2, ec="#111111"))
    ax.set_title("AP@0.5 per class and configuration (box = best for that class)", fontsize=11)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="AP@0.5")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"-> {path}")


def collect_boxes() -> dict[str, list[tuple[float, float, float, float]]]:
    """Normalised (cx, cy, w, h) per class from the training labels."""
    img_dir = ROOT / "data" / "yolo" / "images" / "train"
    lbl_dir = ROOT / "data" / "yolo" / "labels" / "train"
    by_class: dict[str, list[tuple[float, float, float, float]]] = {c: [] for c in CLASSES}
    for f in sorted(lbl_dir.glob("*.txt")):
        img = img_dir / f"{f.stem}.jpg"
        if not img.is_file():
            continue
        for line in f.read_text(encoding="utf-8").splitlines():
            q = line.split()
            if len(q) < 5:
                continue
            ci = int(float(q[0]))
            if not (0 <= ci < len(CLASSES)):
                continue
            cx, cy, w, h = map(float, q[1:5])
            by_class[CLASSES[ci]].append((cx, cy, w, h))
    return by_class


def fig_spatial(boxes: dict[str, list], path: Path) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.4))
    for ax, cls in zip(axes.ravel(), CLASSES):
        arr = np.asarray(boxes[cls], dtype=np.float32) if boxes[cls] else np.zeros((0, 4), np.float32)
        # light background image so the frame is visible
        ax.imshow(np.ones((100, 100, 3)) * 0.93, extent=(0, 1, 1, 0))
        if len(arr) == 0:
            ax.set_title(f"{cls} (0 boxes)", fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])
            continue
        h, xe, ye = np.histogram2d(arr[:, 0], arr[:, 1], bins=40, range=[[0, 1], [0, 1]])
        # light gaussian smoothing so single boxes do not look like dots
        k = np.array([1, 2, 3, 2, 1], dtype=np.float32)
        k /= k.sum()
        h = np.apply_along_axis(lambda m: np.convolve(m, k, mode="same"), 0, h)
        h = np.apply_along_axis(lambda m: np.convolve(m, k, mode="same"), 1, h)
        ax.imshow(h.T, extent=(0, 1, 1, 0), origin="upper", cmap="inferno",
                  interpolation="bilinear")
        ax.add_patch(plt.Rectangle((0, 0), 1, 1, fill=False, ec="#222222", lw=1.2))
        ax.set_title(f"{cls}  (n={len(arr)})", fontsize=9.5)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Where each class sits in the frame (training boxes, normalised)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"-> {path}")


def fig_size_scatter(boxes: dict[str, list], path: Path) -> None:
    """A second read on the same data: object scale per class, which explains the weak classes."""
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    data, labels = [], []
    for cls in CLASSES:
        if not boxes[cls]:
            continue
        arr = np.asarray(boxes[cls], dtype=np.float32)
        area = np.sqrt(np.clip(arr[:, 2] * arr[:, 3], 1e-6, None))
        data.append(area)
        labels.append(f"{cls}\n(n={len(area)})")
    bp = ax.boxplot(data, tick_labels=labels, showfliers=False, patch_artist=True)
    for p in bp["boxes"]:
        p.set_facecolor("#cfe3f3")
    ax.set_ylabel("sqrt(w*h)  [fraction of image side]")
    ax.set_title("Object scale per class -- the weak classes are not the small ones", fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"-> {path}")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    singles = load_singles()
    ensembles = load_ensembles()
    soups = load_soup()
    cols = pick_columns(singles, ensembles, soups)
    print(f"columns: {[c[0] for c in cols]}")
    if cols:
        fig_ap_heatmap(cols, OUT / "fig_ap_heatmap.png")
    boxes = collect_boxes()
    total = sum(len(v) for v in boxes.values())
    print(f"training boxes: {total}")
    fig_spatial(boxes, OUT / "fig_spatial_heatmap.png")
    fig_size_scatter(boxes, OUT / "fig_class_scale.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
