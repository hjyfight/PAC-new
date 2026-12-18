#!/usr/bin/env python3
"""Verify aggregation and export the report and paired image-bootstrap intervals."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import fmean

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

OUT = Path(__file__).resolve().parent
METHODS = ["advpatch", "p1", "p2", "pnap"]
ORDER = ["yolov2", "yolov3", "yolov4", "yolov5s", "yolov5m", "fasterrcnn"]
REGIONS = ["full_canvas_640", "content_rect", "person_roi_per_image"]
FIELDS = ["psnr_db", "ssim", "lpips"]
LABELS = {"advpatch": "AdvPatch", "p1": "PAC-P1", "p2": "PAC-P2", "pnap": "PNAP-YOLO"}


def load(name):
    with (OUT / name).open() as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for field in FIELDS:
            if field in row:
                row[field] = float(row[field])
    return rows


def write(name, rows):
    with (OUT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    assert json.loads((OUT / "status.json").read_text())["status"] == "complete"
    images, persons = load("per_image.csv"), load("per_person.csv")
    summaries, overall = load("summary.csv"), load("overall_summary.csv")
    geometry = json.loads((OUT / "sample_manifest.json").read_text())
    protocol = json.loads((OUT / "protocol.json").read_text())
    groups = {}
    for row in images:
        key = (row["source"], row["method"], row["region"])
        groups.setdefault(key, []).append(row)
    assert len(groups) == 72 and len(images) == 20736
    for group in groups.values():
        assert len(group) == 288 and len({r["image_id"] for r in group}) == 288
        assert all(math.isfinite(r[f]) for r in group for f in FIELDS)
    person_groups = {}
    for row in persons:
        key = (row["source"], row["method"], row["image_id"])
        person_groups.setdefault(key, []).append(row)
    valid_targets = sum(len(g["valid_roi_ids"]) for g in geometry)
    assert len(persons) == valid_targets * 24
    for row in images:
        if row["region"] == "person_roi_per_image":
            group = person_groups[(row["source"], row["method"], row["image_id"])]
            assert len(group) == int(row["roi_count"])
            for f in FIELDS:
                assert abs(row[f] - fmean(p[f] for p in group)) < 1e-12
    for row in summaries:
        group = groups[(row["source"], row["method"], row["region"])]
        for f in FIELDS:
            assert abs(float(row[f+"_mean"]) - fmean(r[f] for r in group)) < 1e-12
    for row in overall:
        selected = [r for r in images if r["method"] == row["method"] and r["region"] == row["region"]]
        for f in FIELDS:
            assert abs(float(row[f+"_mean"]) - fmean(r[f] for r in selected)) < 1e-12

    roi = [r for r in summaries if r["region"] == "person_roi_per_image"]
    roi += [{"source": "six_sources_mean", **r} for r in overall if r["region"] == "person_roi_per_image"]
    comparison = [{"source": r["source"], "method": r["label"], "images": 288,
                   **{f: float(r[f+"_mean"]) for f in FIELDS}} for r in roi]
    write("comparison_roi.csv", comparison)

    seed, draws = 20261111, 2000
    indices = np.random.default_rng(seed).integers(0, 288, size=(draws, 288))
    vectors = {}
    for (source, method, region), group in groups.items():
        ordered = sorted(group, key=lambda r: r["image_id"])
        for f in FIELDS:
            vectors[(source, method, region, f)] = np.asarray([r[f] for r in ordered])
    for method in METHODS:
        for region in REGIONS:
            for f in FIELDS:
                vectors[("six_sources_mean", method, region, f)] = np.mean([vectors[(s, method, region, f)] for s in ORDER], axis=0)
    differences = []
    for source in ORDER + ["six_sources_mean"]:
        for method in ["p1", "p2"]:
            for reference in ["advpatch", "pnap"]:
                for region in REGIONS:
                    for f in FIELDS:
                        delta = vectors[(source, method, region, f)] - vectors[(source, reference, region, f)]
                        samples = delta[indices].mean(axis=1)
                        low, high = np.quantile(samples, [.025, .975])
                        differences.append({"source": source, "method": LABELS[method], "reference": LABELS[reference],
                                            "region": region, "metric": f, "delta_mean": float(delta.mean()),
                                            "ci95_low": float(low), "ci95_high": float(high), "images": 288,
                                            "bootstrap_draws": draws, "bootstrap_seed": seed})
    write("paired_differences.csv", differences)

    def table(rows):
        lines = ["| 方法 | PSNR ↑（dB） | SSIM ↑ | LPIPS ↓ |", "|---|---:|---:|---:|"]
        for r in rows:
            lines.append(f"| {r['label']} | {float(r['psnr_db_mean']):.4f} | {float(r['ssim_mean']):.6f} | {float(r['lpips_mean']):.6f} |")
        return "\n".join(lines)

    roi_overall = [r for r in overall if r["region"] == "person_roi_per_image"]
    v5s = [r for r in summaries if r["source"] == "yolov5s" and r["region"] == "person_roi_per_image"]
    lines = ["已完成 PAC-P1、PAC-P2、AdvPatch 和 PNAP-YOLO 的 PSNR、SSIM、LPIPS 全量计算。",
             "", "日期：2026-11-11。使用当前主表按训练损失选择的 best；六个训练来源各四个补丁，共 24 个补丁。每个补丁覆盖 INRIA Test288/589 人体，累计 6912 个图像–方法对。P1/P2 沿用固定 Bc1/Bc2。",
             "", "主要结果为人体 ROI：先平均每张图中所有有效人体 ROI，再对 288 张图片等权平均；下表再对六个固定训练来源等权平均。六来源不是六个随机训练种子，外观指标也不需要为同一图像在不同目标检测器上重复计算。", "", table(roi_overall),
             "", "你此前关注的 YOLOv5s 来源（AdvPatch s000、seed 1788272031，攻击 AP50 30.40）对应的单独人体 ROI 结果为：", "", table(v5s),
             "", "按各训练来源展开的完整人体 ROI 结果如下。", "",
             "| 来源 | 方法 | PSNR ↑（dB） | SSIM ↑ | LPIPS ↓ |", "|---|---|---:|---:|---:|"]
    for r in summaries:
        if r["region"] == "person_roi_per_image":
            lines.append(f"| {r['source']} | {r['label']} | {float(r['psnr_db_mean']):.4f} | {float(r['ssim_mean']):.6f} | {float(r['lpips_mean']):.6f} |")
    lines += ["", "整图结果同时提供两种范围：完整 640×640 画布包含人工灰色 padding；content_rect 排除 padding，边界仍可能有缩放滤波混合。人体 ROI 为主要结果。", "",
              "去掉 padding 的有效整图，六来源均值：", "", table([r for r in overall if r["region"] == "content_rect"]),
              "", "完整 640×640 画布，六来源均值：", "", table([r for r in overall if r["region"] == "full_canvas_640"]),
              "", "参考图是同一张干净图，所有方法使用相同中心位置、人体框 25% 面积和冻结贴图器，测试 EOT 关闭。计算使用 float32 渲染张量；PSNR/SSIM 转 float64，未用 PNG 或论文拼图。",
              "", "PSNR 以 RGB [0,1]、data_range=1 计算；SSIM 为 11×11 高斯窗口、σ=1.5、RGB 通道平均、总体协方差。LPIPS 使用官方 AlexNet/v0.1、lpips==0.1.4；输入映射并截断到 [-1,1]，人体 ROI 双三次缩放至 224×224（align_corners=False），整图不额外缩放。",
              "", f"SSIM 共同 ROI 排除规则为宽高至少 11 像素：589 个 GT 中 {valid_targets} 个有效；排除 {589-valid_targets} 个。每幅图至少一个有效 ROI。",
              "", "[paired_differences.csv](paired_differences.csv) 给出 P1/P2 相对 AdvPatch、PNAP 的配对差值及 95% 区间，Δ=PAC−对照；PSNR/SSIM 正差更接近干净参考，LPIPS 负差更接近。按图片配对 bootstrap 2000 次；总体差值先在六来源内按同图平均再重采样。区间不包含训练随机性，也未建模未标注的场景聚类。",
              "", "这些分数度量相对干净图的变化；固定色板结果不能单独证明背景取色适配或人眼隐蔽性。当前没有新增人评或环境取色实验，也未重训或重新计算攻击指标。",
              "", "五图一致性检查覆盖 45 个 PSNR、45 个 SSIM、30 个 LPIPS 数值；渲染输入与旧保存张量完全一致。CPU 线程和 cuDNN TF32 设置按旧试测对齐，LPIPS 小幅批量计算误差记录于 [smoke_validation.json](smoke_validation.json)。",
              "", "所有 24 个补丁和 288 对图像/标签均核对 SHA256，渲染时逐对检查补丁支持区域外完全不变；逐人体→逐图→逐来源→总体的平均值已独立复核。",
              "", "可查看 [人体 ROI 汇总](comparison_roi.csv)、[各来源三范围汇总](summary.csv)、[六来源均值](overall_summary.csv)、[逐图指标](per_image.csv)、[逐人体指标](per_person.csv)、[样本和 ROI 清单](sample_manifest.json)、[协议及模型哈希](protocol.json)、[验证记录](validation.json)。",
              "", "复现使用已有项目内环境：`env CUDA_VISIBLE_DEVICES=7 experiments/analysis/psnr_ssim_five_20261018/.venv/bin/python -B experiments/analysis/p_series_advpatch_pnap_metrics_20261111/run_metrics.py --workers 8 --device cuda`。运行入口保护已完成结果，复算请使用独立输出目录。后处理入口为本目录的 `analyze.py`。"]
    (OUT / "report.md").write_text("\n".join(lines) + "\n")
    latex = [r"\begin{tabular}{lrrr}", r"\toprule", r"Method & PSNR $\uparrow$ & SSIM $\uparrow$ & LPIPS $\downarrow$ \\", r"\midrule"]
    for r in roi_overall:
        latex.append(f"{r['label']} & {float(r['psnr_db_mean']):.4f} & {float(r['ssim_mean']):.6f} & {float(r['lpips_mean']):.6f} " + r"\\")
    latex += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "table_roi_overall.tex").write_text("\n".join(latex) + "\n")
    verification = {"passed": True, "all_summary_means_recomputed": True, "roi_to_image_means_checked": 6912,
                    "eligible_targets": valid_targets, "per_image_rows": len(images), "per_person_rows": len(persons),
                    "bootstrap": {"seed": seed, "draws": draws, "unit": "image, paired", "sources": "fixed"},
                    "analyze_sha256": digest(Path(__file__)),
                    "output_sha256": {p.name: digest(p) for p in OUT.iterdir() if p.is_file() and p.suffix in {".csv", ".tex", ".md"}}}
    (OUT / "aggregation_validation.json").write_text(json.dumps(verification, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"overall_roi": comparison[-4:], "yolov5s_roi": [r for r in comparison if r["source"] == "yolov5s"],
                      "eligible_targets": valid_targets, "validation": "passed"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
