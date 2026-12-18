#!/usr/bin/env python3
"""Audit and visualize all six independently trained person-cosine patches."""
import csv
import hashlib
import json
from pathlib import Path

TASK = Path(__file__).resolve().parent
ROOT = TASK.parents[2]
STUDY = TASK / "six_detectors_person_cosine_20261217"
ORDER = ["yolov2", "yolov3", "yolov4", "yolov5s", "yolov5m", "fasterrcnn"]


def read(path):
    return json.loads(path.read_text())


def csv_rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def main():
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    records, audits, patches = [], [], []
    for source in ORDER:
        if source == "yolov2":
            name = "yolov2_person_max_mean_cosine_squared_e200_seed0"
            run, metrics, attack = TASK / "runs" / name, TASK / "metrics" / name, TASK / "attack" / name
        else:
            assert read(STUDY / (source + "_complete.json"))["complete"]
            run, metrics, attack = STUDY / "runs" / source, STUDY / "metrics" / source, STUDY / "attack" / source
        provenance, protocol, result = read(run / "provenance.json"), read(metrics / "protocol.json"), read(attack / "summary.json")
        patch_hash = hashlib.sha256((run / "best.png").read_bytes()).hexdigest()
        assert provenance["source"] == source and provenance["variant"] == "person_max_mean_cosine_squared"
        assert patch_hash == provenance["patch_sha256"] == protocol["patch_sha256"] == result["original_png_sha256"]
        assert read(run / "status.json")["status"] == "complete" and read(metrics / "validation.json")["passed"]
        images, people, summary = csv_rows(metrics / "per_image.csv"), csv_rows(metrics / "per_person.csv"), csv_rows(metrics / "summary.csv")
        assert len(images) == 576 and len(people) == 589
        for image in images:
            if image["region"] != "person_roi_per_image":
                continue
            group = [p for p in people if p["image"] == image["image"]]
            assert len(group) == int(image["roi_count"])
            for field in ["psnr_db", "ssim", "lpips"]:
                assert abs(np.mean([float(p[field]) for p in group])-float(image[field])) < 1e-12
        for row in summary:
            group = [p for p in images if p["region"] == row["region"]]
            assert len(group) == 288
            for field in ["psnr_db", "ssim", "lpips"]:
                assert abs(np.mean([float(p[field]) for p in group])-float(row[field+"_mean"])) < 1e-12
        with Image.open(run / "best.png") as image:
            patch = image.convert("RGB").copy()
        with Image.open(run / "natural_reference.png") as image:
            reference = image.convert("RGB").copy()
        ratio = float(np.asarray(patch, dtype=np.float64).mean()/np.asarray(reference, dtype=np.float64).mean())
        roi = next(r for r in summary if r["region"] == "person_roi_per_image")
        content = next(r for r in summary if r["region"] == "content_rect")
        clean, natural, dap = result["clean"], result["natural_reference"], result["dap"]
        assert dap["images"] == 288 and dap["targets"] == 589 and dap["detector"] == source
        record = {"detector": source, "clean_map50_pct": clean["map50_pct"], "natural_map50_pct": natural["map50_pct"],
                  "dap_map50_pct": dap["map50_pct"], "dap_map50_95_pct": 100*dap["map50_95"],
                  "asr_pct": 100*dap["conditional_asr"], "natural_asr_pct": 100*natural["conditional_asr"],
                  "asr_numerator": dap["conditional_asr_numerator"], "asr_denominator": dap["conditional_asr_denominator"],
                  "roi_psnr_db": float(roi["psnr_db_mean"]), "roi_ssim": float(roi["ssim_mean"]), "roi_lpips": float(roi["lpips_mean"]),
                  "content_psnr_db": float(content["psnr_db_mean"]), "content_ssim": float(content["ssim_mean"]),
                  "content_lpips": float(content["lpips_mean"]), "mean_rgb_ratio": ratio, "patch_sha256": patch_hash,
                  "run": str(run), "metrics": str(metrics), "attack": str(attack)}
        records.append(record)
        audits.append({"detector": source, "passed": True, "image_rows": 576, "person_rows": 589,
                       "same_png_for_appearance_and_attack": True, "aggregation_verified": True})
        patches.append(patch)
    assert len({r["patch_sha256"] for r in records}) == 6
    with (STUDY / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (STUDY / "validation.json").write_text(json.dumps({"passed": True, "detectors": audits}, indent=2)+"\n")
    font = ImageFont.truetype(str(ROOT / "experiments/analysis/psnr_ssim_five_20261018/runtime/yolo_config/Arial.ttf"), 17)
    canvas = Image.new("RGB", (980, 760), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (record, patch) in enumerate(zip(records, patches)):
        x, y = 20+(index%3)*320, 10+(index//3)*375
        draw.text((x, y), record["detector"], font=font, fill="black")
        canvas.paste(patch, (x, y+30))
        draw.text((x, y+337), f"AP50 {record['dap_map50_pct']:.2f}%  ASR {record['asr_pct']:.2f}%", font=font, fill="black")
    canvas.save(STUDY / "patches_comparison.png")
    text = ["已完成六个检测器的独立逐人体候选框＋余弦训练与全量评估。YOLOv2 沿用已完成的同方法结果，其他五个检测器各自重新训练补丁。", "",
            "统一协议：614 张训练图，200 轮，seed=0，416×416 训练输入，300×300 RGB 补丁，Adam lr=0.001，loss weights=1/4/0.5；测试 288 图、589 人体，640×640，patch area=0.25，EOT 关闭。有效 batch size=16；Faster R-CNN 使用 micro batch=4、按样本数累积梯度。", "",
            "Faster R-CNN 的训练分数为原生 RPN 对象性 sigmoid×ROI 人物 softmax（COCO person=1），候选框、RPN 分数和 ROI logits 已与原生前向核对；YOLO 使用原生 objectness×person probability。候选框中心落入 GT 人体框后取最高分，图内逐人体平均，再逐图平均。", "",
            "| 检测器 | Clean AP50 (%) | 自然图 AP50 (%) | DAP AP50 (%) | DAP AP50:95 (%) | 条件 ASR (%) | PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in records:
        text.append(f"| {r['detector']} | {r['clean_map50_pct']:.4f} | {r['natural_map50_pct']:.4f} | {r['dap_map50_pct']:.4f} | {r['dap_map50_95_pct']:.4f} | {r['asr_pct']:.4f} | {r['roi_psnr_db']:.4f} | {r['roi_ssim']:.6f} | {r['roi_lpips']:.6f} |")
    text.extend(["", "上表图像指标为人体 ROI，逐人体→逐图→总体平均。summary.csv 同时保存去除 padding 的有效整图指标和自然图 ASR。条件 ASR 以各检测器干净图中 conf≥0.5、IoU≥0.5 检出的 GT 为分母。", "",
                 "所有结果来自各自训练源模型的白盒评估；补丁不是同一张 YOLOv2 补丁的迁移结果。自然图对照用于判断优化是否优于单纯贴图遮挡。", "",
                 "这些是按论文重写的候选框损失解释版本。作者原始 DAP 实现、原始狼狗参考图和部分训练细节尚未取得；当前采用项目现有狗/自行车照片。原论文描述以干净检测器预测作为参考，本实验使用真实 GT，因此不能直接宣称精确复现论文 mAP。", "",
                 "patches_comparison.png 展示六张实际最佳 PNG；validation.json 核对补丁哈希和逐人体→逐图→总体聚合。"])
    (STUDY / "report.md").write_text("\n".join(text)+"\n")
    print(json.dumps(records), flush=True)


if __name__ == "__main__":
    main()
