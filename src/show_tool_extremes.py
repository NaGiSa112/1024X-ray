"""Render the extreme-size `tool` instances at high zoom, to check what the class contains.

    python src/show_tool_extremes.py

Why: a reviewer asked whether the clip-like objects in a bag scan should be labelled `tool`.
The answer has to come from what our own 126 tool instances actually are, not from memory, so
this prints the size distribution and renders the 12 largest plus 12 smallest instances at
200 px each with their native pixel size, which is where a household clip (small, plastic,
spring-loaded) would show up if it had ever been labelled as a tool.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(r"E:\X光")
IMG = ROOT / "data" / "yolo" / "images" / "train"
LBL = ROOT / "data" / "yolo" / "labels" / "train"
OUT = ROOT / ".tmp" / "tool_zoom_check.png"
TOOL = 6


def main() -> int:
    items = []
    for f in sorted(LBL.glob("*.txt")):
        p = IMG / f"{f.stem}.jpg"
        if not p.exists():
            continue
        with Image.open(p) as im:
            W, H = im.size
        for line in f.read_text(encoding="utf-8").splitlines():
            q = line.split()
            if len(q) < 5 or int(float(q[0])) != TOOL:
                continue
            cx, cy, bw, bh = map(float, q[1:5])
            wpx, hpx = bw * W, bh * H
            items.append({"stem": f.stem, "cx": cx, "cy": cy,
                          "bw": bw, "bh": bh, "wpx": wpx, "hpx": hpx})
    if not items:
        print("no tool instances found")
        return 1
    items.sort(key=lambda r: -(r["wpx"] * r["hpx"]))
    side = sorted((r["wpx"] * r["hpx"]) ** 0.5 for r in items)
    print(f"tool instances: {len(items)}")
    print(f"  largest : {items[0]['wpx']:.0f} x {items[0]['hpx']:.0f} px")
    print(f"  smallest: {items[-1]['wpx']:.1f} x {items[-1]['hpx']:.1f} px")
    print(f"  median side: {side[len(side)//2]:.0f} px")

    picks = items[:12] + items[-12:]
    tiles = []
    for r in picks:
        p = IMG / f"{r['stem']}.jpg"
        with Image.open(p) as im:
            im = im.convert("RGB")
            W, H = im.size
            x1 = int((r["cx"] - r["bw"] / 2) * W)
            y1 = int((r["cy"] - r["bh"] / 2) * H)
            x2 = int((r["cx"] + r["bw"] / 2) * W)
            y2 = int((r["cy"] + r["bh"] / 2) * H)
            pad = int(max(r["wpx"], r["hpx"]) * 0.35) + 10
            box = (max(0, x1 - pad), max(0, y1 - pad), min(W, x2 + pad), min(H, y2 + pad))
            if box[2] - box[0] < 20 or box[3] - box[1] < 20:
                continue
            crop = im.crop(box).resize((200, 200), Image.LANCZOS)
        d = ImageDraw.Draw(crop)
        d.rectangle([0, 0, 199, 199], outline=(255, 226, 60), width=2)
        d.text((3, 2), f"{r['stem']} {int(r['wpx'])}x{int(r['hpx'])}px", fill=(255, 255, 255))
        tiles.append(crop)

    cols = 6
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 200, rows * 212 + 16), (18, 18, 18))
    ImageDraw.Draw(sheet).text((4, 3), "TOOL instances -- top 12 largest then 12 smallest (zoomed)",
                              fill=(120, 255, 160))
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet.paste(t, (c * 200, 16 + r * 212))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(OUT)
    print(f"-> {OUT}  ({len(tiles)} tiles)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
