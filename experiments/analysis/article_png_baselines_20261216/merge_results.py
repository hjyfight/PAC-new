"""Validate both PNG runs and merge the eight-method comparison."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
NEW = ROOT / "experiments/analysis/article_png_metrics_20261216"
METHODS = ["advpatch", "pnap", "nap", "tsea", "cap", "advreal", "p1", "p2"]
LABELS = {"advpatch": "AdvPatch", "pnap": "PNAP-YOLO", "nap": "NAP", "tsea": "T-SEA",
          "cap": "CAP", "advreal": "AdvReal-2D", "p1": "PAC-P1", "p2": "PAC-P2"}
FIELDS = ["psnr_db", "ssim", "lpips"]
REGIONS = ["person_roi_per_image", "content_rect"]


def read(path):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for field in FIELDS:
            if field in row:
                row[field] = float(row[field])
    return rows


def write(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(rows):
    rows = sorted(rows, key=lambda r: METHODS.index(r["method"]))
    lines = ["| 方法 | PSNR ↑（dB） | SSIM ↑ | LPIPS ↓ |", "|---|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['label']} | {float(row['psnr_db_mean']):.4f} | {float(row['ssim_mean']):.6f} | {float(row['lpips_mean']):.6f} |")
    return "\n".join(lines)


def main():
    dest = OUT / "comparison"
    dest.mkdir(exist_ok=True)
    for folder in [NEW, OUT]:
        assert json.loads((folder / "status.json").read_text())["status"] == "complete"
        assert json.loads((folder / "validation.json").read_text())["passed"]
    first, second = [json.loads((folder / "protocol.json").read_text()) for folder in [NEW, OUT]]
    common = ["preprocess", "patch_input", "metric_input", "patch_area_fraction", "test_eot", "reference",
              "regions", "ssim_parameters", "roi_rule", "aggregation", "renderer_code_sha256", "dataset_audit_sha256"]
    assert all(first[k] == second[k] for k in common)
    assert first["lpips"] == second["lpips"]
    geometry = [json.loads((folder / "sample_manifest.json").read_text()) for folder in [NEW, OUT]]
    assert geometry[0] == geometry[1]
    images = read(NEW / "per_image.csv") + read(OUT / "per_image.csv")
    persons = read(NEW / "per_person.csv") + read(OUT / "per_person.csv")
    summary = read(NEW / "summary.csv") + read(OUT / "summary.csv")
    overall = read(NEW / "overall_summary.csv") + read(OUT / "overall_summary.csv")
    assert len(images) == 6 * 288 * 8 * 2
    assert len(persons) == 6 * 589 * 8
    assert len(summary) == 6 * 8 * 2 and len(overall) == 8 * 2
    groups, person_groups = {}, {}
    for row in images:
        assert all(math.isfinite(row[f]) for f in FIELDS)
        groups.setdefault((row["source"], row["method"], row["region"]), []).append(row)
    for row in persons:
        person_groups.setdefault((row["source"], row["method"], row["image_id"]), []).append(row)
    for group in groups.values():
        assert len(group) == 288 and len({r["image_id"] for r in group}) == 288
    for row in images:
        if row["region"] == "person_roi_per_image":
            group = person_groups[(row["source"], row["method"], row["image_id"])]
            assert len(group) == int(row["roi_count"])
            assert all(abs(row[f] - fmean(p[f] for p in group)) < 1e-12 for f in FIELDS)
    for row in summary:
        group = groups[(row["source"], row["method"], row["region"])]
        assert all(abs(float(row[f + "_mean"]) - fmean(r[f] for r in group)) < 1e-12 for f in FIELDS)
    for row in overall:
        group = [r for r in summary if r["method"] == row["method"] and r["region"] == row["region"]]
        assert len(group) == 6
        assert all(abs(float(row[f + "_mean"]) - fmean(float(r[f + "_mean"]) for r in group)) < 1e-12 for f in FIELDS)
    overall.sort(key=lambda r: (REGIONS.index(r["region"]), METHODS.index(r["method"])))
    for name, rows in [("per_image.csv", images), ("per_person.csv", persons), ("summary.csv", summary), ("overall_summary.csv", overall)]:
        write(dest / name, rows)
    artifacts, paths = {}, []
    for source in first["sources"]:
        artifacts[source] = {**first["artifacts"][source], **second["artifacts"][source]}
        for method in METHODS:
            item = artifacts[source][method]
            path = ROOT / item["path"]
            assert sha(path) == item["sha256"]
            paths.append({"source": source, "method": LABELS[method], "png": str(path), "sha256": item["sha256"]})
    write(dest / "patch_images.csv", paths)
    protocol = {k: first[k] for k in common + ["sources", "lpips", "versions"]}
    protocol.update(date="2026-12-16", methods=LABELS, artifacts=artifacts,
                    input_runs=[str(NEW), str(OUT)], source_count=6, patches=48,
                    source_note="Six fixed training sources, equally weighted; not random seed repetitions")
    (dest / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n")
    lines = ["已完成新 PAC 结果与五种其他基线的同协议对照。", "",
             "日期：2026-12-16。八种方法、六个固定训练来源、每来源每方法一个补丁，共 48 个 PNG；每补丁覆盖 INRIA Test288/589 人体，总计 13824 个图像—补丁对。新增补算 PNAP-YOLO、NAP、T-SEA、CAP、AdvReal-2D，原新批次 AdvPatch、PAC-P1/P2 结果按同协议复用。", "",
             "人体 ROI，六来源等权平均：", "", table([r for r in overall if r["region"] == "person_roi_per_image"]), "",
             "去掉人工 padding 的有效整图，六来源等权平均：", "", table([r for r in overall if r["region"] == "content_rect"]), "",
             "YOLOv5s 单独结果，人体 ROI：", "", table([r for r in summary if r["source"] == "yolov5s" and r["region"] == "person_roi_per_image"]), "",
             "YOLOv5s 单独结果，去 padding 有效整图：", "", table([r for r in summary if r["source"] == "yolov5s" and r["region"] == "content_rect"]), "",
             "YOLOv5s 的 AdvPatch/P1/P2 分别使用用户指定的 article/images/main/raw.png、59_0.45.png、62_0.419.png（原生 288×288）；其余均使用对应来源按训练损失选出的 best 补丁 PNG，并验证与补丁张量的 8-bit 导出一致。实际输入路径和哈希见 patch_images.csv。", "",
             "统一协议：PNG RGB/255；原始干净图 RGB(127,127,127) 居中补成正方形，再 PIL 双线性缩放到 640×640；补丁原生尺寸直接双线性缩放到各人体框 25% 面积的方形贴片，位于框中心，测试 EOT 关闭。人体 ROI 为全部 GT 人框，589 个均满足宽高至少 11 像素；先平均图内 ROI，再平均 288 张图，再六来源等权平均。", "",
             "PSNR/SSIM 使用 float32 渲染张量转 float64；RGB data_range=1；SSIM 11×11 高斯窗口、sigma=1.5、总体协方差、RGB 通道平均。LPIPS 使用官方 AlexNet/v0.1、lpips==0.1.4，输入映射并截断至 [-1,1]，ROI 双三次缩放至 224×224，align_corners=False；有效整图不额外缩放。两批的预处理、几何、样本与模型哈希完全一致。", "",
             "所有 48 个 PNG 哈希、人体→图片→来源→六来源聚合均独立核对。两批的逐图和逐人体数据已合并；各来源完整结果见 summary.csv，六来源均值见 overall_summary.csv，完整冻结协议见 protocol.json，验证记录见 validation.json。", "",
             "这些指标度量与同一干净图的差异，是隐蔽性的辅助评价；没有新增人评或对新 PNG 补丁重新测攻击 AP/ASR。DAP 尚无匹配的完整六来源补丁，因此没有纳入本表。"]
    (dest / "report.md").write_text("\n".join(lines) + "\n")
    for region, name in [("person_roi_per_image", "table_roi.tex"), ("content_rect", "table_content.tex")]:
        tex = [r"\begin{tabular}{lrrr}", r"\toprule", r"Method & PSNR $\uparrow$ & SSIM $\uparrow$ & LPIPS $\downarrow$ \\", r"\midrule"]
        for row in overall:
            if row["region"] == region:
                tex.append(f"{row['label']} & {float(row['psnr_db_mean']):.4f} & {float(row['ssim_mean']):.6f} & {float(row['lpips_mean']):.6f} " + r"\\")
        tex += [r"\bottomrule", r"\end{tabular}"]
        (dest / name).write_text("\n".join(tex) + "\n")
    validation = {"passed": True, "sources": 6, "methods": 8, "patches_verified": 48,
                  "image_method_pairs": 13824, "per_image_rows": len(images), "per_person_rows": len(persons),
                  "protocols_match": True, "all_means_independently_verified": True,
                  "output_sha256": {p.name: sha(p) for p in dest.iterdir() if p.is_file() and p.suffix in {".csv", ".md", ".tex", ".json"}}}
    (dest / "validation.json").write_text(json.dumps(validation, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"overall": overall, "yolov5s": [r for r in summary if r["source"] == "yolov5s"],
                      "validation": {k: v for k, v in validation.items() if k != "output_sha256"}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
