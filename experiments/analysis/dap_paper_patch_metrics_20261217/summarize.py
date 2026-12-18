"""Check the DAP screenshot evaluation and export a self-contained report."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
METHODS = ["dap_dog", "dap_bicycle"]
FIELDS = ["psnr_db", "ssim", "lpips"]
LABELS = {"dap_dog": "DAP 截图：狗", "dap_bicycle": "DAP 截图：自行车"}


def read(path):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for field in FIELDS:
            if field in row:
                row[field] = float(row[field])
    return rows


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(rows):
    lines = ["| 补丁 | PSNR ↑（dB） | SSIM ↑ | LPIPS ↓ |", "|---|---:|---:|---:|"]
    for row in sorted(rows, key=lambda r: METHODS.index(r["method"])):
        lines.append(f"| {LABELS[row['method']]} | {float(row['psnr_db_mean']):.4f} | {float(row['ssim_mean']):.6f} | {float(row['lpips_mean']):.6f} |")
    return "\n".join(lines)


def main():
    assert json.loads((OUT / "status.json").read_text())["status"] == "complete"
    assert json.loads((OUT / "validation.json").read_text())["passed"]
    crops = json.loads((OUT / "crop_manifest.json").read_text())
    assert sha(OUT / "DAP_CVPR2024.pdf") == crops["paper_sha256"]
    assert sha(OUT / "page2_300dpi.png") == crops["page_png_sha256"]
    with Image.open(OUT / "page2_300dpi.png") as page:
        for method in METHODS:
            item = crops["patches"][method]
            assert sha(Path(item["path"])) == item["sha256"]
            with Image.open(item["path"]) as patch:
                assert np.array_equal(np.asarray(patch), np.asarray(page.crop(item["box_xyxy_on_page"])))
    images, persons = read(OUT / "per_image.csv"), read(OUT / "per_person.csv")
    summaries, overall = read(OUT / "summary.csv"), read(OUT / "overall_summary.csv")
    assert len(images) == 1152 and len(persons) == 1178
    groups, local_groups = {}, {}
    for row in images:
        assert all(math.isfinite(row[f]) for f in FIELDS)
        groups.setdefault((row["method"], row["region"]), []).append(row)
    for row in persons:
        local_groups.setdefault((row["method"], row["image_id"]), []).append(row)
    assert len(groups) == 4
    for group in groups.values():
        assert len(group) == 288 and len({r["image_id"] for r in group}) == 288
    for row in images:
        if row["region"] == "person_roi_per_image":
            local = local_groups[(row["method"], row["image_id"])]
            assert len(local) == int(row["roi_count"])
            assert all(abs(row[f] - fmean(r[f] for r in local)) < 1e-12 for f in FIELDS)
    for row in summaries + overall:
        group = groups[(row["method"], row["region"])]
        assert all(abs(float(row[f + "_mean"]) - fmean(r[f] for r in group)) < 1e-12 for f in FIELDS)
    sample = OUT / "example_images/paper_fig3"
    manifest = json.loads((sample / "manifest.json").read_text())
    with np.load(sample / "exact_metric_inputs.npz") as arrays:
        for method in ["clean"] + METHODS:
            digest = hashlib.sha256(arrays[method].tobytes()).hexdigest()
            assert digest == manifest["tensor_sha256"][method]
            if method != "clean":
                assert all(r["attacked_tensor_sha256"] == digest for r in images
                           if r["method"] == method and r["image"] == "person_and_bike_095.png")
    lines = ["已完成 DAP 正式论文补丁截图的 PSNR、SSIM、LPIPS 全量评测。", "",
             "日期：2026-12-17。来源为 CVPR 2024 正式论文《DAP: A Dynamic Adversarial Patch for Evading Person Detectors》，PDF 第 2 页（印刷页 24596）图 3(a)。该面板展示狗和自行车两张 DAP 补丁，均截取并分别评测。", "",
             "人体 ROI：每张截图补丁覆盖全部 288 张图、589 个人体；先平均每图内全部人体 ROI，再对 288 张图等权平均。", "", table([r for r in overall if r["region"] == "person_roi_per_image"]), "",
             "去掉人工 padding 的有效整图：", "", table([r for r in overall if r["region"] == "content_rect"]), "",
             "截图来源：DAP_CVPR2024.pdf；原页面截图：page2_300dpi.png；图 3 截图：figure3_screenshot.png；裁剪位置示意：figure3_crop_locations.png；计算补丁：dap_dog.png 和 dap_bicycle.png。", "",
             "固定以 300 DPI 渲染 PDF，按 crop_manifest.json 中的坐标截取两个 130×130 RGB 方形面板。补丁不包含图注、括号或文字；没有颜色编辑、去噪或提前缩放。PNG RGB/255 后直接由冻结贴图器双线性缩放到各 GT 人框对应的贴片大小。", "",
             "干净图以 RGB(127,127,127) 居中填充成正方形，PIL 双线性缩放至 640×640。每个 GT 人体框中心贴方形补丁，边长 round(sqrt(0.25×框宽×框高))；测试 EOT 关闭，补丁支持区域外保持完全一致。全部 589 个 ROI 宽高至少 11 像素。", "",
             "PSNR/SSIM 在实际贴图后的 float32 RGB 张量上转 float64 计算，data_range=1；SSIM 为 11×11 高斯窗口、sigma=1.5、总体协方差、RGB 通道平均。LPIPS 使用官方预训练 AlexNet、net=alex、version=0.1、lpips==0.1.4；输入映射并截断至 [-1,1]，人体 ROI 双三次缩放 224×224、align_corners=False；有效整图不额外缩放。", "",
             "每个结果代表一张论文截图补丁的全测试集评测。论文图注没有标注其训练来源；因此不将两张截图记作六个模型各自生成的补丁，也不作六来源平均。截图经历论文显示和 PDF 栅格化，因此这些数值描述展示图的评测，不能视为作者原始补丁文件的精确复现。", "",
             "per_image.csv、per_person.csv 为逐图和逐人体指标；summary.csv 和 overall_summary.csv 保存均值及图间标准差；protocol.json 保存计算协议和模型哈希；crop_manifest.json 保存源 PDF、原页面和补丁截图哈希。", "",
             "example_images/paper_fig3/ 保存固定样本 person_and_bike_095.png 的干净图、贴图、有效整图与人体 ROI；exact_metric_inputs.npz 是精确 float32 计算输入，示例图 PNG 是 8-bit 展示版本。裁剪像素、样本哈希、逐人体→逐图→总体聚合以及保存示例与实际指标输入均已独立核对。"]
    (OUT / "report.md").write_text("\n".join(lines) + "\n")
    validation = {"passed": True, "paper_and_crops_sha256_verified": True, "crop_pixels_exactly_match_page": True,
                  "patches": 2, "images_per_patch": 288, "targets_per_patch": 589, "image_patch_pairs": 576,
                  "per_image_rows": 1152, "per_person_rows": 1178,
                  "all_means_independently_verified": True, "example_inputs_match_metrics": True}
    (OUT / "aggregation_validation.json").write_text(json.dumps(validation, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"results": overall, "validation": validation}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
