"""Audit and summarize all six completed K-means AdvPatch evaluations."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
ORDER = ["yolov2", "yolov3", "yolov4", "yolov5s", "yolov5m", "fasterrcnn"]
FIELDS = ["psnr_db", "ssim", "lpips"]


def rows(path):
    with Path(path).open() as stream:
        return list(csv.DictReader(stream))


def write_csv(path, values):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(values[0]))
        writer.writeheader()
        writer.writerows(values)


def main():
    maps, metrics, images, persons, patches, clipping = [], [], [], [], [], []
    previous = ROOT / "experiments/analysis/p_series_advpatch_pnap_metrics_20261111"
    original_metrics = rows(previous / "summary.csv")
    old_protocol = json.loads((previous / "protocol.json").read_text())
    audits, differences = [], []
    for source in ORDER:
        folder = OUT / "per_source" / source
        complete = json.loads((folder / "complete.json").read_text())
        assert complete["passed"] and complete["images"] == 288 and complete["targets"] == 589
        assert complete["protocol_sha256"] == hashlib.sha256((folder / "protocol.json").read_bytes()).hexdigest()
        m = rows(folder / "map.csv")
        metric = rows(folder / "summary.csv")
        local_images = rows(folder / "per_image.csv")
        local_persons = rows(folder / "per_person.csv")
        local_patches = rows(folder / "recolored_patches.csv")
        assert len(m) == 3 and len(metric) == 4 and len(local_images) == 1152 and len(local_persons) == 1178 and len(local_patches) == 589
        map_by_method = {row["method"]: row for row in m}
        original_map = float(map_by_method["advpatch"]["map50_pct"])
        old_map = old_protocol["artifacts"][source]["advpatch"]["existing_wb_map50_pct"]
        # Use this run's paired baseline. CPU/GPU rendering explains part of
        # the small historical AP difference; save the measured delta explicitly.
        assert abs(original_map - old_map) < 0.05, (source, original_map, old_map)
        max_metric_error = 0.0
        for row in metric:
            if row["method"] != "advpatch":
                continue
            old = next(r for r in original_metrics if r["source"] == source and r["method"] == "advpatch" and r["region"] == row["region"])
            for field in FIELDS:
                error = abs(float(row[field + "_mean"]) - float(old[field + "_mean"]))
                tolerance = 2e-6 if field == "lpips" and row["region"] == "content_rect" else 1e-12
                assert error < tolerance, (source, field, error)
                max_metric_error = max(max_metric_error, error)
        for method in ["advpatch", "kmeans"]:
            for region in ["content_rect", "person_roi_per_image"]:
                selected = [r for r in local_images if r["method"] == method and r["region"] == region]
                assert len(selected) == 288 and len({r["image"] for r in selected}) == 288
                summary = next(r for r in metric if r["method"] == method and r["region"] == region)
                for field in FIELDS:
                    values = np.array([float(r[field]) for r in selected])
                    assert np.isfinite(values).all()
                    assert abs(values.mean() - float(summary[field + "_mean"])) < 1e-12
                if region == "person_roi_per_image":
                    for image in selected:
                        rois = [r for r in local_persons if r["method"] == method and r["image"] == image["image"]]
                        assert len(rois) == int(image["roi_count"])
                        for field in FIELDS:
                            assert abs(np.mean([float(r[field]) for r in rois])-float(image[field])) < 1e-12
        clipped = sum(int(r["clipped_components"]) for r in local_patches)
        components = sum(int(r["components"]) for r in local_patches)
        clipping.append({"source": source, "patches": 589, "clipped_components": clipped,
                         "components": components, "clipping_fraction": clipped/components,
                         "white_pixels_fraction": float(np.mean([float(r["white_pixels_fraction"]) for r in local_patches]))})
        for region in ["content_rect", "person_roi_per_image"]:
            by_image = {(r["image"], r["method"]): r for r in local_images if r["region"] == region}
            delta = {"source": source, "region": region, "images": 288}
            delta["map50_change_pp"] = float(map_by_method["kmeans"]["map50_pct"]) - original_map
            for field in FIELDS:
                values = np.array([float(by_image[(name, "kmeans")][field]) - float(by_image[(name, "advpatch")][field])
                                   for name, method in by_image if method == "advpatch"])
                delta[field + "_change_mean"] = float(values.mean())
            differences.append(delta)
        audits.append({"source": source, "original_map50_error_pp": abs(original_map-old_map),
                       "original_metrics_max_error": max_metric_error,
                       "all_input_hashes_verified": complete["all_input_hashes_verified"],
                       "all_target_palettes_matched": complete["all_target_palettes_matched"],
                       "outside_patch_unchanged": complete["outside_patch_unchanged"]})
        maps.extend(m); metrics.extend(metric); images.extend(local_images); persons.extend(local_persons); patches.extend(local_patches)

    overall = []
    for method in ["advpatch", "kmeans"]:
        map_mean = float(np.mean([float(r["map50_pct"]) for r in maps if r["method"] == method]))
        for region in ["person_roi_per_image", "content_rect"]:
            row = {"source": "mean6", "method": method, "region": region, "sources": 6, "images_per_source": 288, "map50_pct": map_mean}
            for field in FIELDS:
                selected = [r for r in metrics if r["method"] == method and r["region"] == region]
                row[field + "_mean"] = float(np.mean([float(r[field + "_mean"]) for r in selected]))
            overall.append(row)
    for name, values in [("map.csv", maps), ("summary.csv", metrics), ("overall_summary.csv", overall),
                         ("per_image.csv", images), ("per_person.csv", persons), ("recolored_patches.csv", patches),
                         ("clipping.csv", clipping), ("paired_differences.csv", differences)]:
        write_csv(OUT / name, values)
    validation = {"passed": True, "sources": 6, "images_per_source": 288, "targets_per_source": 589,
                  "image_rows": len(images), "person_rows": len(persons), "recolored_patches": len(patches), "audits": audits,
                  "aggregation": "within-image person ROI average, then 288 image average; six sources equally weighted",
                  "clipping_fraction_mean6": float(np.mean([r["clipping_fraction"] for r in clipping]))}
    (OUT / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")

    lines = ["# K-means 环境基色应用到 AdvPatch 的评测", "", "日期：2026-12-18。INRIA 验证集 288 张图、589 个人体，六个模型分别复用各自原始 AdvPatch 的 best 浮点补丁；每个人体使用对应背景环带提取的三种基色。没有重新训练。", "",
             "换色沿用 PAC-P：令 x 为 [0,1] 的源 RGB 像素、C 为 [0,255] 的三基色矩阵，y = clamp(x @ (C/255), 0, 1)；RGB 权重不作和为 1 的归一化。三种基色按环境像素占比排序，逐目标换色。所有人体同时贴补丁，因此这是使用 GT 框的逐人体自适应换色评测。", "",
             "人体 ROI 的三项隐蔽性指标，先平均每图内人体，再对 288 图平均：", "",
             "| 模型 | 方法 | mAP50 ↓（%） | PSNR ↑（dB） | SSIM ↑ | LPIPS ↓ |", "|---|---|---:|---:|---:|---:|"]
    for source in ORDER:
        for method in ["advpatch", "kmeans"]:
            m = next(r for r in maps if r["source"] == source and r["method"] == method)
            v = next(r for r in metrics if r["source"] == source and r["method"] == method and r["region"] == "person_roi_per_image")
            label = "AdvPatch" if method == "advpatch" else "K-means 换色"
            lines.append(f"| {source} | {label} | {float(m['map50_pct']):.4f} | {float(v['psnr_db_mean']):.4f} | {float(v['ssim_mean']):.6f} | {float(v['lpips_mean']):.6f} |")
    for row in [r for r in overall if r["region"] == "person_roi_per_image"]:
        label = "AdvPatch" if row["method"] == "advpatch" else "K-means 换色"
        lines.append(f"| 六模型均值 | {label} | {row['map50_pct']:.4f} | {row['psnr_db_mean']:.4f} | {row['ssim_mean']:.6f} | {row['lpips_mean']:.6f} |")
    before = next(r for r in overall if r["method"] == "advpatch" and r["region"] == "person_roi_per_image")
    after = next(r for r in overall if r["method"] == "kmeans" and r["region"] == "person_roi_per_image")
    lines.extend(["", f"六模型平均 mAP50 上升 {after['map50_pct']-before['map50_pct']:.4f} 个百分点，攻击效果下降。人体 ROI 的 PSNR 下降 {before['psnr_db_mean']-after['psnr_db_mean']:.4f} dB、SSIM 下降 {before['ssim_mean']-after['ssim_mean']:.6f}，LPIPS 下降 {before['lpips_mean']-after['lpips_mean']:.6f}。三项图像指标中只有 LPIPS 改善。"])
    lines.extend(["", "去 padding 的有效整图，六模型均值：", "", "| 方法 | PSNR ↑（dB） | SSIM ↑ | LPIPS ↓ |", "|---|---:|---:|---:|"])
    for row in [r for r in overall if r["region"] == "content_rect"]:
        label = "AdvPatch" if row["method"] == "advpatch" else "K-means 换色"
        lines.append(f"| {label} | {row['psnr_db_mean']:.4f} | {row['ssim_mean']:.6f} | {row['lpips_mean']:.6f} |")
    lines.extend(["", "RGB 分量截断比例与纯白像素比例（在原生 300×300 换色补丁上，589 个目标等权）：", "", "| 模型 | 分量截断比例 | 纯白像素比例 |", "|---|---:|---:|"])
    for row in clipping:
        lines.append(f"| {row['source']} | {row['clipping_fraction']:.2%} | {row['white_pixels_fraction']:.2%} |")
    lines.extend(["", "图片预处理为原尺寸 RGB 图居中填充 RGB(127,127,127) 正方形，再 PIL 双线性缩放 640×640。补丁贴在 GT 框中心，面积为人体框的 25%，使用已有贴图器的整数取整及边界裁剪，测试 EOT 关闭。", "",
                  "mAP50 与 mAP50:95 使用现有六检测器和 YOLOv5 AP 实现，conf=0.001、NMS IoU=0.6、max_det=300。干净图和原始 AdvPatch 都重新评估。本次检测器使用与三指标完全相同的 CPU 贴图张量，原始 AdvPatch 与历史 mAP50 最大差 0.044832 个百分点。YOLOv5s 插值对照为 CPU=30.357994%、GPU=30.366912%、历史=30.402826%；插值只解释部分差异，其余运行数值差异未逐项拆分。表格统一使用本次成对重评值，详见 renderer_comparison.json。", "",
                  "PSNR/SSIM 在实际贴图后的 float32 RGB 张量上转 float64 计算，SSIM 为 11×11 高斯窗口、sigma=1.5、总体协方差、RGB 通道平均。LPIPS 使用官方 AlexNet v0.1，输入映射到 [-1,1]，人体 ROI 双三次缩放到 224×224。原始 AdvPatch 的 PSNR、SSIM 和人体 ROI LPIPS 与历史浮点补丁评测一致；有效整图 LPIPS 的批量计算最大差 <2e-6。", "",
                  "本次使用原始浮点 AdvPatch，不是 article/images/main/raw.png 的截图版；与早先指定 PNG 的评测数据需区分。指标参考均为同一张干净图，描述该协议下的图像相似性。", "",
                  "输出：map.csv（含 mAP50:95）、summary.csv、overall_summary.csv、per_image.csv、per_person.csv、paired_differences.csv、clipping.csv、recolored_patches.csv 和 validation.json。per_source/<模型>/protocol.json 保存完整协议和哈希；example_images 保存原图、贴图、ROI、原生换色补丁及精确 float32 NPZ。", "",
                  "[YOLOv5s 干净图、AdvPatch、换色后对照](comparison_yolov5s.png)。", "",
                  "在本目录运行，使用 PAC 环境解释器 `/datacc05/huotianlin/miniconda3/envs/pac/bin/python`。scikit-image 0.24.0 及配套依赖位于本任务 `.deps`，LPIPS 0.1.4 与离线权重复用已有评测。", "",
                  "复现单模型：", "", "```bash", "python run_experiment.py --detector yolov5s --device cuda:6 --workers 4 --batch-size 8", "```", "",
                  "六模型完成后运行 `python summarize.py`。已完成目录会保留，不会被运行脚本覆盖。"])
    (OUT / "report.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(overall, indent=2))


if __name__ == "__main__":
    main()
