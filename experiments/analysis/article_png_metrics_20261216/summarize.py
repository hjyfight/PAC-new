"""Independently check aggregation and publish the PNG-input results."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
OLD = ROOT / "experiments/analysis/p_series_advpatch_pnap_metrics_20261111"
METHODS = ["advpatch", "p1", "p2"]
SOURCES = ["yolov2", "yolov3", "yolov4", "yolov5s", "yolov5m", "fasterrcnn"]
REGIONS = ["person_roi_per_image", "content_rect"]
FIELDS = ["psnr_db", "ssim", "lpips"]
LABELS = {"advpatch": "AdvPatch", "p1": "PAC-P1", "p2": "PAC-P2"}


def load(path):
    with path.open() as stream:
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


def table(rows):
    text = ["| 方法 | PSNR ↑（dB） | SSIM ↑ | LPIPS ↓ |", "|---|---:|---:|---:|"]
    for row in rows:
        text.append(f"| {row['label']} | {float(row['psnr_db_mean']):.4f} | {float(row['ssim_mean']):.6f} | {float(row['lpips_mean']):.6f} |")
    return "\n".join(text)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    assert json.loads((OUT / "status.json").read_text())["status"] == "complete"
    protocol = json.loads((OUT / "protocol.json").read_text())
    images, persons = load(OUT / "per_image.csv"), load(OUT / "per_person.csv")
    summary, overall = load(OUT / "summary.csv"), load(OUT / "overall_summary.csv")
    geometry = json.loads((OUT / "sample_manifest.json").read_text())
    assert len(images) == 6 * 288 * 3 * 2
    assert len(persons) == 6 * 589 * 3
    assert len(summary) == 6 * 3 * 2 and len(overall) == 3 * 2
    valid_targets = sum(len(g["valid_roi_ids"]) for g in geometry)
    assert valid_targets == 589
    person_groups, image_groups = {}, {}
    for row in persons:
        person_groups.setdefault((row["source"], row["method"], row["image_id"]), []).append(row)
    for row in images:
        assert all(math.isfinite(row[f]) for f in FIELDS)
        image_groups.setdefault((row["source"], row["method"], row["region"]), []).append(row)
        if row["region"] == "person_roi_per_image":
            group = person_groups[(row["source"], row["method"], row["image_id"])]
            assert len(group) == int(row["roi_count"])
            for field in FIELDS:
                assert abs(row[field] - fmean(p[field] for p in group)) < 1e-12
    for group in image_groups.values():
        assert len(group) == 288 and len({r["image_id"] for r in group}) == 288
    for row in summary:
        group = image_groups[(row["source"], row["method"], row["region"])]
        for field in FIELDS:
            assert abs(float(row[field + "_mean"]) - fmean(r[field] for r in group)) < 1e-12
    for row in overall:
        group = [r for r in summary if r["method"] == row["method"] and r["region"] == row["region"]]
        assert len(group) == 6
        for field in FIELDS:
            assert abs(float(row[field + "_mean"]) - fmean(float(r[field + "_mean"]) for r in group)) < 1e-12

    manifest = []
    for source in SOURCES:
        for method in METHODS:
            artifact = protocol["artifacts"][source][method]
            path = ROOT / artifact["path"]
            assert digest(path) == artifact["sha256"]
            manifest.append({"source": source, "method": LABELS[method], "png": str(path),
                             "sha256": artifact["sha256"], "native_size": "x".join(map(str, artifact["native_size"])),
                             "selection": artifact["selection"]})
    write("patch_images.csv", manifest)
    previous = load(OLD / "overall_summary.csv")
    changes = []
    for row in overall:
        old = next(r for r in previous if r["method"] == row["method"] and r["region"] == row["region"])
        for field in FIELDS:
            changes.append({"method": row["label"], "region": row["region"], "metric": field,
                            "previous_float_tensor_mean": float(old[field + "_mean"]),
                            "new_png_input_mean": float(row[field + "_mean"]),
                            "new_minus_previous": float(row[field + "_mean"]) - float(old[field + "_mean"])})
    write("comparison_previous.csv", changes)

    lines = ["已完成用户指定补丁 PNG 的六来源 PSNR、SSIM、LPIPS 全量评测。", "",
             "日期：2026-12-16。YOLOv5s 的 AdvPatch 使用 article/images/main/raw.png，PAC-P1 使用 59_0.45.png，PAC-P2 使用 62_0.419.png。P1/P2 按用户给出的顺序对应。",
             "", "其余五个训练来源使用各自生成的 best 补丁对应 PNG（15 张已逐像素验证为原浮点补丁的截断 8-bit 导出）。全部 18 张 PNG 以 RGB uint8 解码后除以 255，保持原生尺寸；由冻结贴图器直接双线性缩放到人体框对应贴片大小，没有提前缩放到 300×300。三个指定 PNG 原生为 288×288，其余生成 PNG 为 300×300。",
             "", "每个补丁覆盖 INRIA Test 全部 288 张图、589 个人体，累计 5184 个图像—补丁对。未重新训练，也未计算新补丁的攻击 AP/ASR。", "",
             "人体 ROI，六个训练来源等权平均：", "", table([r for r in overall if r["region"] == "person_roi_per_image"]), "",
             "去掉人工 padding 的有效整图，六来源等权平均：", "", table([r for r in overall if r["region"] == "content_rect"]), "",
             "YOLOv5s 单独结果，人体 ROI：", "", table([r for r in summary if r["source"] == "yolov5s" and r["region"] == "person_roi_per_image"]), "",
             "YOLOv5s 单独结果，去 padding 的有效整图：", "", table([r for r in summary if r["source"] == "yolov5s" and r["region"] == "content_rect"]), "",
             "参考是同一张干净图；PIL RGB 原尺寸居中填充 RGB(127,127,127) 正方形后，双线性缩放到 640×640。每个 GT 人体框中心放置方形补丁，边长 round(sqrt(0.25×框宽×框高))，测试 EOT 关闭。支持区域外保持完全一致。",
             "", "人体 ROI 是全部 GT 人体框，floor/ceil 坐标并裁到图像边界，宽高至少 11 像素；589 个全部有效。各图先平均所有 ROI，再平均 288 张图，最后六个固定训练来源等权平均。这六个来源不是六个随机训练种子。",
             "", "PSNR：RGB [0,1]，data_range=1，MSE 转 float64；SSIM：11×11 高斯窗口，σ=1.5，K1=0.01，K2=0.03，RGB 通道平均，总体协方差。LPIPS：官方 AlexNet/v0.1，lpips==0.1.4，输入映射并截断到 [-1,1]，ROI 双三次缩放 224×224、align_corners=False；有效整图不额外缩放。计算输入为贴图后 float32 张量，不包含检测框、文字或展示拼图。",
             "", "[patch_images.csv](patch_images.csv) 记录全部实际 PNG 的绝对路径与 SHA256；[summary.csv](summary.csv) 提供各来源结果；[overall_summary.csv](overall_summary.csv) 提供六来源均值；[per_image.csv](per_image.csv)、[per_person.csv](per_person.csv) 为逐图和逐人体指标；[protocol.json](protocol.json) 保存完整参数与模型哈希。",
             "", "example_images/<source>/ 保存固定样本 person_and_bike_095.png 的干净图、贴图、去 padding 图和 ROI；exact_metric_inputs.npz 保存精确 float32 计算输入，PNG 是 8-bit 展示版本。",
             "", "[comparison_previous.csv](comparison_previous.csv) 仅记录与 2026-11-11 浮点补丁实验的数值变化；本次既更换了 YOLOv5s 的三张补丁，也统一采用 PNG 输入，因此变化不能只归因于算法。所有样本/标签、补丁图片哈希、支持区域外不变和逐人体→逐图→逐来源→六来源平均均已核对。",
             "", "这些分数描述与干净图的相似程度，可作为隐蔽性的辅助量；本次没有人评、背景适配实验或新补丁攻击效果评测。"]
    (OUT / "report.md").write_text("\n".join(lines) + "\n")
    latex = [r"\begin{tabular}{lrrr}", r"\toprule", r"Method & PSNR $\uparrow$ & SSIM $\uparrow$ & LPIPS $\downarrow$ \\", r"\midrule"]
    for row in overall:
        if row["region"] == "person_roi_per_image":
            latex.append(f"{row['label']} & {float(row['psnr_db_mean']):.4f} & {float(row['ssim_mean']):.6f} & {float(row['lpips_mean']):.6f} " + r"\\")
    latex += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "table_roi_overall.tex").write_text("\n".join(latex) + "\n")
    validation = {"passed": True, "sources": 6, "methods": 3, "pngs_verified": 18,
                  "eligible_targets": 589, "image_method_pairs": 5184,
                  "per_image_rows": len(images), "per_person_rows": len(persons),
                  "all_summary_means_independently_recomputed": True,
                  "roi_to_image_means_checked": len(person_groups),
                  "output_sha256": {p.name: digest(p) for p in OUT.iterdir() if p.is_file() and p.suffix in {".csv", ".md", ".tex"}}}
    (OUT / "aggregation_validation.json").write_text(json.dumps(validation, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"overall": overall, "yolov5s": [r for r in summary if r["source"] == "yolov5s"],
                      "validation": validation}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
