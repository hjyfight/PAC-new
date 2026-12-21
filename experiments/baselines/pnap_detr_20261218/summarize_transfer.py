"""Audit the DETR-trained PNAP row across three target detectors."""

import csv
import json
from pathlib import Path

import numpy as np

RUN = Path(__file__).resolve().parent
SOURCE = RUN / "whitebox"
TARGETS = ["yolov5s", "fasterrcnn", "detr"]


def read(path):
    return json.loads(path.read_text())


def main():
    trained = read(SOURCE / "train_complete.json")
    assert trained["passed"] and trained["epochs"] == 500 and trained["steps"] == 38500
    results = []
    for target in TARGETS:
        native = SOURCE / ("coco_eval" if target == "detr" else f"transfer_coco/{target}")
        project = SOURCE / ("eval" if target == "detr" else f"transfer_eval/{target}")
        clean, patch = read(native / "clean/metrics.json"), read(native / "whitebox_best/metrics.json")
        old_clean, old_patch = read(project / "clean/metrics.json"), read(project / "whitebox_best/metrics.json")
        assert patch["patch_sha256"] == old_patch["patch_sha256"] == trained["best_sha256"]
        assert patch["optimization_source"] == old_patch["optimization_source"] == "detr"
        assert clean["weights_sha256"] == patch["weights_sha256"] == old_patch["weights_sha256"]
        assert all(r["images"] == 288 and r["targets"] == 589 for r in [clean, patch, old_clean, old_patch])
        before, after = read(project / "clean/detected_gt.json"), read(project / "whitebox_best/detected_gt.json")
        numerator = denominator = 0
        for a, b in zip(before, after, strict=True):
            assert a["image"] == b["image"]
            x, y = np.asarray(a["detected_gt"], bool), np.asarray(b["detected_gt"], bool)
            assert x.shape == y.shape
            numerator += int((x & ~y).sum()); denominator += int(x.sum())
        assert numerator == old_patch["conditional_asr_numerator"] and denominator == old_patch["conditional_asr_denominator"]
        results.append({"target": target, "relation": "whitebox" if target == "detr" else "blackbox_transfer",
                        "clean_coco_map50_pct": clean["map50_pct"], "pnap_coco_map50_pct": patch["map50_pct"],
                        "coco_map50_drop_pp": clean["map50_pct"] - patch["map50_pct"],
                        "clean_project_map50_pct": old_clean["map50_pct"], "pnap_project_map50_pct": old_patch["map50_pct"],
                        "asr_pct": old_patch["conditional_asr"] * 100, "asr_numerator": numerator,
                        "asr_denominator": denominator, "patch_sha256": patch["patch_sha256"]})
    with (SOURCE / "three_detector_results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0])); writer.writeheader(); writer.writerows(results)
    averages = {field: float(np.mean([r[field] for r in results])) for field in
                ["clean_coco_map50_pct", "pnap_coco_map50_pct", "coco_map50_drop_pp", "clean_project_map50_pct", "pnap_project_map50_pct"]}
    lines = ["# DETR 训练的 PNAP：三目标检测器结果", "",
             "同一张 PNAP best 补丁：DETR 作为训练源，完成 500 轮、38500 次更新；best 按训练损失选择。YOLOv5s、Faster R-CNN 为黑盒迁移，DETR 为白盒。", "",
             "主结果统一采用官方 COCOeval 的 person 类 mAP50（%），maxDets=100。全部单元使用 INRIA Test288、589 个人体、640 输入、人框中心面积 25% 补丁、无测试 EOT。", "",
             "| 方法 | YOLOv5s | Faster R-CNN | DETR | Avg. |", "|---|---:|---:|---:|---:|"]
    for label, field in [("Clean", "clean_coco_map50_pct"), ("PNAP", "pnap_coco_map50_pct"), ("下降（百分点）", "coco_map50_drop_pp")]:
        lines.append("| " + label + " | " + " | ".join(f"{r[field]:.4f}" for r in results) + f" | {averages[field]:.4f} |")
    lines.extend(["", "ASR：clean 下 conf/IoU=0.5 检出的 GT 在贴补丁后漏检比例。", "",
                  "| 目标 | ASR (%) | 漏检/clean 检出 |", "|---|---:|---:|"])
    for row in results:
        lines.append(f"| {row['target']} | {row['asr_pct']:.4f} | {row['asr_numerator']}/{row['asr_denominator']} |")
    lines.extend(["", "旧工程 YOLO AP 匹配口径，保留作诊断：", "",
                  "| 方法 | YOLOv5s | Faster R-CNN | DETR | Avg. |", "|---|---:|---:|---:|---:|"])
    for label, field in [("Clean", "clean_project_map50_pct"), ("PNAP", "pnap_project_map50_pct")]:
        lines.append("| " + label + " | " + " | ".join(f"{r[field]:.4f}" for r in results) + f" | {averages[field]:.4f} |")
    lines.extend(["", "DETR 无 NMS 的重复查询使旧 YOLO AP 的匹配口径与官方 COCOeval 存在明显差异，因此主结果使用官方口径。截图 Table S1 的其他方法只有论文表值，未核实其完整 AP 实现、权重和输入协议；不能把本次官方 PNAP 行与这些旧值直接混表比较。", "",
                  "三列补丁 SHA-256 完全一致：`" + trained["best_sha256"] + "`。原始官方 AP、预测及 clean 对照保存在 coco_eval/ 和 transfer_coco/；ASR 计数及旧工程 AP 在 eval/ 和 transfer_eval/。"])
    (SOURCE / "three_detector_report.md").write_text("\n".join(lines) + "\n")
    validation = {"passed": True, "training_source": "detr", "epochs": 500, "steps": 38500,
                  "same_patch_sha256": trained["best_sha256"], "results": results, "averages": averages,
                  "asr_counts_recomputed": True}
    (SOURCE / "three_detector_validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    print(json.dumps(validation, indent=2))


if __name__ == "__main__":
    main()
