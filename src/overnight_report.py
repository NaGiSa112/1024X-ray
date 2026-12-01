"""Morning report for the overnight member project.

    python src/overnight_report.py

Reads whatever the overnight run produced and writes a single markdown summary that
states, per candidate member: its single-model score (selection-free, trustworthy),
whether it entered the fusion, what the fusion scored, and whether a submission was
exported.  Missing artefacts are reported as missing rather than skipped silently, so a
half-finished overnight run is visible instead of looking like a clean negative result.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

ROOT = Path(r"E:\X光")
LOGS = ROOT / "runs" / "chain_logs"
PROJ = ROOT / "runs" / "first_test"
OUT = ROOT / "跨夜报告_成员扩展.md"

BASELINE = 0.8489
ONLINE_BASELINE = 77.312
REF = {
    "S3": 0.8160, "B": 0.8007, "F": 0.7873, "H1": 0.7566,
    "S4": 0.8104, "T1": 0.8130, "RT-DETR": 0.6456,
}


def load(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def read_log_tail(path: Path, n: int = 40) -> list[str]:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return lines[-n:]
    except Exception:  # noqa: BLE001
        return []


def main() -> int:
    now = datetime.now()
    singles = load(LOGS / "overnight_singles.json") or []
    fusion = load(LOGS / "overnight_fusion.json") or []
    sub = ROOT / "results_test2_submit_y11.json"

    md: list[str] = []
    md.append("# 跨夜项目报告：异构成员扩展（YOLO11）\n")
    md.append(f"生成时间：{now:%Y-%m-%d %H:%M}\n")
    md.append(f"对比基线：本地 mAP50 **{BASELINE:.4f}**（线上 {ONLINE_BASELINE}）\n")

    md.append("\n## 一、结论\n")
    if fusion:
        top = max(fusion, key=lambda r: r["fused"])
        delta = top["fused"] - BASELINE
        if sub.is_file() and delta > 0.10:
            md.append(f"- **新提交文件已生成**：`{sub.name}`（{sub.stat().st_size/1e6:.2f} MB）")
            md.append(f"- 融合 {top['label']}：本地 **{top['fused']:.4f}**（{delta:+.4f}）")
        else:
            md.append(f"- **没有生成新提交文件**。最好的融合是 {top['label']} = {top['fused']:.4f}"
                      f"（相对基线 {delta:+.4f}），未超过 +0.10 的导出门槛。")
            md.append(f"- 维持现有提交：`results_test2_submit_v3.json`（线上 {ONLINE_BASELINE}）")
    else:
        md.append("- **融合测试没有产出**（候选单模型分数可能低于 0.75 门槛，或训练失败）。")

    md.append("\n## 二、单模型成绩（不受组合选择影响，可信）\n")
    if singles:
        md.append("| 模型 | 推理分辨率 | mAP50 | drinkbottle | tool | knife |")
        md.append("| --- | ---: | ---: | ---: | ---: | ---: |")
        for r in sorted(singles, key=lambda x: -x["mAP50"]):
            md.append(f"| {r['model']} | {r['imgsz']} | **{r['mAP50']:.4f}** | "
                      f"{r['drink']:.4f} | {r['tool']:.4f} | {r['knife']:.4f} |")
    else:
        md.append("（无记录）")

    md.append("\n**参照已有成员：**\n")
    md.append("| 模型 | mAP50 |")
    md.append("| --- | ---: |")
    for k, v in sorted(REF.items(), key=lambda kv: -kv[1]):
        md.append(f"| {k} | {v:.4f} |")

    md.append("\n## 三、融合结果（仅预先指定的假设，未做搜索）\n")
    if fusion:
        md.append("| 假设 | 成员 | 融合 mAP50 | 相对基线 |")
        md.append("| --- | --- | ---: | ---: |")
        for r in sorted(fusion, key=lambda x: -x["fused"]):
            md.append(f"| {r['label']} | {r['models']} | **{r['fused']:.4f}** | "
                      f"{r['fused']-BASELINE:+.4f} |")
    else:
        md.append("（无记录）")

    md.append("\n## 四、过程日志（尾部）\n")
    tail = read_log_tail(LOGS / "overnight_members.log", 30)
    if tail:
        md.append("```")
        md.extend(tail)
        md.append("```")
    else:
        md.append("（日志文件缺失）")

    md.append("\n## 五、判读须知\n")
    md.append("- 单模型分数是可信的；融合分数在 489 张验证集上有 ±1~2 分的噪声，"
              "**小于 2 分的提升不要当真**（11-25 就是本地 +1.34、线上 −0.26）。")
    md.append("- 只有当某个候选的单模型 ≥ 0.75 才会进入融合测试；低于该值的成员"
              "会像 RT-DETR（0.6456）一样拖低融合。")
    md.append("- 若没有生成新提交文件，说明这条路今晚没有产生可交付的收益，"
              f"线上成绩仍以 {ONLINE_BASELINE} 为准。")

    text = "\n".join(md) + "\n"
    OUT.write_text(text, encoding="utf-8")
    print(text)
    print(f"-> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
