"""Generate 数字台账.md: every headline number with its script, artifact and protocol.

    python src/make_number_ledger.py

Why.  R3's review asked for a ledger because the same claim appeared with different values in
different documents (for example the local fusion score was written as 0.849 in the README and
0.8590 in the archive; the transfer rate as 5.4% in one file and 0.85 in another).  A number is
only defensible if you can name the script that produced it, the file it lives in, and the exact
protocol (images, resolution, TTA, confidence floor, IoU).  This generator reads the artifacts and
emits the table, so the document cannot drift from the data.

Every row is emitted only if the underlying file exists; a missing artifact is printed as
MISSING rather than silently producing a number.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(r"E:\X光")
OUT = ROOT / "数字台账.md"
CLASSES = ["drinkbottle", "glassbottle", "knife", "laptop",
           "metalbottle", "pressuretank", "tool", "umbrella"]


def jload(p: Path):
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def main() -> int:
    rows = []

    # ---- fusion results (the headline local numbers)
    ens = ROOT / "runs" / "audit" / "ensemble"
    for d, label in (
        ("20261201_152153_F-B-H1-D-G-S2-SOUP", "v3 + SOUP 成员（已提交，线上 77.367）"),
        ("20261122_114415_F-B-H1-D-G-S2-S3", "v3（S3 成员，线上 77.312）"),
        ("20261208_123628_F-B-H1-D-G-S2-SOUP-S6", "S6 作为第 8 成员"),
        ("20261208_124035_F-B-H1-D-S6-S2-SOUP", "S6 替换 G"),
        ("20261208_124414_F-B-H1-G-S6-S2-SOUP", "S6 替换 D"),
        ("20261208_002336_F-B-H1-D-TH-S2-SOUP", "补标模型 TH 替换 G"),
        ("20261208_071636_F-B-H1-D-RT120-S2-SOUP", "RT-DETR 替换 G"),
        ("20261208_115025_F-B-H1-D-XV8X-S2-SOUP", "YOLOv8x 替换 G"),
    ):
        m = jload(ens / d / "metrics.json")
        if m is None:
            rows.append(("—", label, "src/ensemble_eval.py", f"runs/audit/ensemble/{d}/metrics.json",
                         "MISSING", ""))
            continue
        ious = {float(it["iou_thr"]): it["mAP50"] for it in m.get("fused_by_iou", [])
                if isinstance(it, dict)}
        best = max(ious, key=ious.get) if ious else None
        rows.append((f"**{ious[best]:.4f}**" if best is not None else "—", label,
                     "src/ensemble_eval.py",
                     f"runs/audit/ensemble/{d}/metrics.json",
                     f"489 图；conf 0.001；TTA；WBF iou={best}；pycocotools AP@0.5；8 类等权", ""))

    # ---- single model scores
    cs = jload(ROOT / "runs" / "audit" / "hetero_eval" / "custom_singles.json") or []
    for rec in cs:
        name, imgsz, ap = rec.get("model"), rec.get("imgsz"), rec.get("mAP50")
        if ap is None:
            continue
        # smoke-test runs are not results; they would otherwise dominate the table
        if "smoke" in str(name).lower():
            continue
        pc = rec.get("per_class") or {}
        rows.append((f"{ap:.4f}", f"单模型 {name}", "src/eval_custom.py",
                     "runs/audit/hetero_eval/custom_singles.json",
                     f"{imgsz}px；TTA；conf 0.001；AP@0.5；tool={pc.get('tool', float('nan')):.4f}",
                     ""))

    # ---- five-fold paired comparison
    cv = jload(ROOT / "runs" / "audit" / "cv5" / "cv5.json") or []
    for r in cv:
        rows.append((f"{r['cv8_mean']:.4f} ± {r['cv8_sd']:.4f}",
                     f"5 折 CV：{r['config']} {r['preds']}", "src/cv5_score.py",
                     "runs/audit/cv5/cv5.json",
                     "489 图分 5 折；缓存预测；AP@0.5；均值±标准差", ""))

    # ---- per-class NMS study
    nms = jload(ROOT / "runs" / "audit" / "perclass_nms" / "perclass_nms.json")
    if nms:
        rows.append((f"{nms['mean_base']:.4f} → {nms['mean_best']:.4f}",
                     "按类 NMS 阈值搜索", "src/perclass_nms_search.py",
                     "runs/audit/perclass_nms/perclass_nms.json",
                     "缓存融合预测；每类独立搜索 8 个阈值；AP@0.5", ""))

    # ---- class-weighted fusion
    cw = jload(ROOT / "runs" / "audit" / "classweight_fuse" / "classweight_fuse.json")
    if cw:
        best = max(cw["results"], key=lambda r: r["mAP50"])
        base = next((r for r in cw["results"] if r["alpha"] == 0.0), None)
        rows.append((f"{base['mAP50']:.4f} → {best['mAP50']:.4f}" if base else f"{best['mAP50']:.4f}",
                     f"按类加权融合（alpha={best['alpha']}）", "src/fuse_classweighted.py",
                     "runs/audit/classweight_fuse/classweight_fuse.json",
                     "缓存预测重算；每成员按类 AP 加权；AP@0.5", ""))

    # ---- online scores
    on = jload(ROOT / "runs" / "online_scores.json")
    if on:
        for k, v in (on.get("submissions") or {}).items() if isinstance(on.get("submissions"), dict) else []:
            rows.append((f"{v}", f"线上 {k}", "平台提交（人工）", "runs/online_scores.json",
                         "官方 mAP@0.5", ""))
        for rec in (on.get("history") or []):
            if isinstance(rec, dict) and rec.get("online") is not None:
                rows.append((f"{rec['online']}", f"线上 {rec.get('version', rec.get('note', ''))}",
                             "平台提交（人工）", "runs/online_scores.json", "官方 mAP@0.5", ""))

    lines = [
        "# 数字台账",
        "",
        "> 由 `src/make_number_ledger.py` 从结果文件自动生成，避免文档与数据脱节。",
        "> 每行给出：**数字 → 产出脚本 → 结果文件 → 口径**。四项缺一不可；缺文件的行标 MISSING。",
        "",
        "## 一、融合结果",
        "",
        "| 数字 | 配置 | 产出脚本 | 结果文件 | 口径 |",
        "| ---: | --- | --- | --- | --- |",
    ]
    fusion = [r for r in rows if r[2] == "src/ensemble_eval.py"]
    for r in fusion:
        lines.append(f"| {r[0]} | {r[1]} | `{r[2]}` | `{r[3]}` | {r[4]} |")

    lines += ["", "## 二、单模型结果", "",
              "| 数字 | 模型 | 产出脚本 | 结果文件 | 口径 |",
              "| ---: | --- | --- | --- | --- |"]
    for r in rows:
        if r[2] == "src/eval_custom.py":
            lines.append(f"| {r[0]} | {r[1]} | `{r[2]}` | `{r[3]}` | {r[4]} |")

    lines += ["", "## 三、统计与阈值研究", "",
              "| 数字 | 项目 | 产出脚本 | 结果文件 | 口径 |",
              "| ---: | --- | --- | --- | --- |"]
    for r in rows:
        if r[2] in ("src/cv5_score.py", "src/perclass_nms_search.py", "src/fuse_classweighted.py"):
            lines.append(f"| {r[0]} | {r[1]} | `{r[2]}` | `{r[3]}` | {r[4]} |")

    lines += ["", "## 四、线上成绩", "",
              "| 数字 | 版本 | 来源 | 文件 | 口径 |",
              "| ---: | --- | --- | --- | --- |"]
    for r in rows:
        if r[2] == "平台提交（人工）":
            lines.append(f"| {r[0]} | {r[1]} | {r[2]} | `{r[3]}` | {r[4]} |")

    lines += [
        "", "## 五、口径约定（所有本地数字共用）", "",
        "| 项 | 值 |", "| --- | --- |",
        "| **口径版本** | **v2（2026-12-08 起）**，见 `评分口径v2_20261208.md`；主指标为 `dense8` |",
        "| 验证集 | 489 张，与 5023 张训练图内容不相交（`runs/audit/E_content_disjoint_val.txt`） |",
        "| **标注完整性** | 不完整：drinkbottle 缺 30%、pressuretank 缺 26%（高分预测口径）。`orig8` 因此偏低 |",
        "| **决策门槛** | `dense8` 配对 5 折差需 > 2σ（近相似配置 ≥1.5 分，差异大者 ≥3 分） |",
        "| 置信度下限 | 0.001（融合与单模型评测一致） |",
        "| NMS IoU（模型内） | 0.7 |",
        "| max_det | 300 |",
        "| TTA | 开启（多尺度 + 翻转） |",
        "| 融合方式 | WBF，合并 IoU 0.5 / 0.55 两档均报 |",
        "| AP 计算 | pycocotools，iouThr=[0.5]，8 类等权平均 |",
        "| 成员分辨率 | 混合：F/B/S2/SOUP/T1/S3 用 1280，H1/D/G 用 1024，RT-DETR 用 640 |",
        "",
        "## 六、已知的口径陷阱（踩过的坑，务必避免）", "",
        "1. **图片 id 偏移**：`runs/audit/pred_cache/*.json` 用 0 基 id，`gt.json` 用 1 基。"
        "混用会让全部预测整体错一张，且分数只掉一点，很难发现。",
        "2. **类别顺序**：训练标签顺序是 drinkbottle, glassbottle, knife, laptop, metalbottle, "
        "pressuretank, tool, umbrella；提交文件槽位顺序是 knife, tool, glassbottle, drinkbottle, "
        "metalbottle, laptop, umbrella, pressuretank。**必须按类名映射，不能按 id。**",
        "3. **IoU 阈值不可跨档相减**：iou 0.5 与 0.55 是两个不同的融合配置，它们的分数不能互相做差。"
        "（T1 的 \"−0.27\" 就是这么来的：0.8462@0.5 − 0.8489@0.55；同阈值下是 −1.02。）",
        "4. **验证集是选择集**：489 张同时用于成员选点、融合阈值、汤配方、逐成员分辨率选择。"
        "任何本地分都是\"选择后的极大值\"，不是留出测试。",
        "5. **可测门槛 0.8 分**：5 折配对差值标准差 0.39 分（`runs/audit/cv5/cv5.json`），"
        "小于 0.8 分的差异不可与噪声区分。",
        "",
    ]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    n_missing = sum(1 for r in rows if r[4] == "MISSING")
    print(f"-> {OUT}  ({len(lines)} 行, {len(rows)} 个数字, {n_missing} 个 MISSING)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
