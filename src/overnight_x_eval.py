"""Wait for the YOLOv8x run, then evaluate it and test it inside the ensemble.

    python src/overnight_x_eval.py --wait-min 300
    python src/overnight_x_eval.py --skip-fusion

Why the comparison has a caveat that must be reported honestly.  The large backbone starts from
COCO weights, whereas every current member started from EDS-1 X-ray pretraining.  The project
already has a warning sign: YOLO11x from COCO scored 0.7010 at 1024 while YOLOv8l from EDS
scored 0.7838.  So this run measures "bigger backbone WITHOUT domain pretraining", and a loss
must not be read as "bigger backbones are useless" without that qualification.

Procedure:
  1. wait until results.csv shows the planned epochs (best_map50.pt appears after epoch 1, so its
     existence is not a readiness signal)
  2. score the model at 1024 and 1280 with TTA on the same 489 images
  3. if it beats 0.75, register it as a member and test the ensemble with it replacing G
  4. write a short report
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(r"E:\X光")
PY = ROOT / ".venv" / "Scripts" / "python.exe"
RUN = ROOT / "runs" / "first_test" / "X_v8x"
LOG = ROOT / "runs" / "chain_logs" / "X_v8x-chain.log"
OUT = ROOT / "V8X大骨干结果.md"


def log(msg: str) -> None:
    line = f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def epochs_done() -> int:
    csv = RUN / "results.csv"
    if not csv.is_file():
        return 0
    try:
        return sum(1 for _ in csv.read_text(encoding="utf-8").splitlines()) - 1
    except OSError:
        return 0


def run(cmd: list[str]) -> str:
    p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    return (p.stdout or "") + (p.stderr or "")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait-min", type=int, default=300)
    ap.add_argument("--planned", type=int, default=30)
    ap.add_argument("--skip-fusion", action="store_true")
    args = ap.parse_args()

    deadline = time.time() + args.wait_min * 60
    best = RUN / "weights" / "best_map50.pt"
    while time.time() < deadline:
        done = epochs_done()
        if done >= args.planned and best.is_file():
            time.sleep(20)
            break
        log(f"waiting: {done}/{args.planned} epochs")
        time.sleep(120)

    done = epochs_done()
    log(f"training finished with {done} epochs")
    if not best.is_file():
        log("no checkpoint produced; aborting")
        return 1

    results = {}
    for imgsz in (1024, 1280):
        tag = f"XV8X_{imgsz}"
        log(f"evaluating {imgsz}")
        out = run([str(PY), "src/eval_custom.py", "--weights", str(best),
                   "--imgsz", str(imgsz), "--tta", "--tag", tag])
        m = re.search(r"mAP50\s+([0-9.]+)", out)
        per = dict(re.findall(r"(drink|tool|knife|glass|ptank)\s+([0-9.]+)", out))
        if m:
            results[imgsz] = {"mAP50": float(m.group(1)), "per_class": per}
            log(f"  {imgsz}: mAP50 {m.group(1)}  {per}")
        else:
            log(f"  {imgsz}: could not parse\n{out[-500:]}")

    # reference points for the report
    refs = {"B": 0.7838, "F": 0.7858, "S3": 0.8160, "SOUP": 0.8187,
            "YOLO11x(COCO)": 0.7010, "fused_best": 0.8590}

    fusion_note = "not attempted"
    if not args.skip_fusion and results:
        top = max(results.items(), key=lambda kv: kv[1]["mAP50"])
        log(f"best single: {top[0]} -> {top[1]['mAP50']:.4f}")
        if top[1]["mAP50"] >= 0.75:
            log("above 0.75, testing inside the ensemble (replace G)")
            ep = ROOT / "src" / "ensemble_eval.py"
            src = ep.read_text(encoding="utf-8")
            if '"XV8X"' not in src:
                src = src.replace(
                    '    "SOUP": ROOT / "weights/soup_S1S3T1.pt",',
                    '    "SOUP": ROOT / "weights/soup_S1S3T1.pt",\n'
                    '    "XV8X": ROOT / "runs/first_test/X_v8x/weights/best_map50.pt",')
                ep.write_text(src, encoding="utf-8")
            out = run([str(PY), "src/ensemble_eval.py", "--models", "F,B,H1,D,XV8X,S2,SOUP",
                       "--imgsz-map", f"F=1280,B=1280,S2=1280,SOUP=1280,XV8X={top[0]}",
                       "--iou-grid", "0.5,0.55"])
            m = re.search(r"fused_iou\d+\s+([0-9.]+)", out)
            fusion_note = m.group(1) if m else f"parse failed: {out[-300:]}"
            log(f"  fused with XV8X replacing G: {fusion_note}")
        else:
            fusion_note = f"skipped (single {top[1]['mAP50']:.4f} below the 0.75 member bar)"
            log(f"  {fusion_note}")

    lines = [
        "# YOLOv8x 大骨干实验结果",
        "",
        f"生成时间: {time.strftime('%Y-%m-%d %H:%M')}",
        "",
        "## 配置",
        "",
        "| 项 | 值 |",
        "| --- | --- |",
        "| 骨干 | YOLOv8x（68.2M 参数，258 GFLOPs） |",
        "| 初始化 | **COCO**（无 X 光领域预训练） |",
        f"| 轮数 | {done} |",
        "| 数据 | yolo_x_semi：5023 原始 + 2277 test2 伪标签 + 人工纠错 |",
        "| 输入 / batch | 1024 / 4 |",
        "",
        "## 结果",
        "",
    ]
    for imgsz, r in sorted(results.items()):
        lines.append(f"- **@{imgsz} + TTA**: mAP50 **{r['mAP50']:.4f}**")
    lines += ["", "## 参照", "", "| 模型 | 初始化 | mAP50 |", "| --- | --- | ---: |"]
    for k, v in refs.items():
        init = {"YOLO11x(COCO)": "COCO", "fused_best": "—"}.get(k, "EDS-1 X光")
        lines.append(f"| {k} | {init} | {v:.4f} |")
    lines += [
        "", "## 融合测试", "", f"- 用 XV8X 替换 G：**{fusion_note}**（当前最好 0.8590）", "",
        "## 必须说明的混淆", "",
        "本次实验把**骨干规模**和**是否用 X 光领域预训练**混在了一起：",
        "",
        "- 现有成员全部从 EDS-1（X 光）初始化，本次从 COCO 初始化",
        "- 项目已有的反向证据：YOLO11x 从 COCO 初始化只有 0.7010，而 YOLOv8l 从 EDS 初始化有 0.7838",
        "- 所以即使 v8x 低于 v8l，**也不能推出\"大骨干没用\"**，只能说\"COCO 初始化的大骨干比 EDS 初始化的小骨干差\"",
        "",
        "## 日志",
        "",
        "```",
    ]
    try:
        lines += LOG.read_text(encoding="utf-8").splitlines()[-25:]
    except OSError:
        pass
    lines += ["```", ""]
    OUT.write_text("\n".join(lines), encoding="utf-8")
    log(f"report -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
