#!/usr/bin/env python3
"""Run separately named DAP loss interpretations without replacing the failed run."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

TASK = Path(__file__).resolve().parent
ROOT = TASK.parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:2")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--det-loss", choices=["image_max", "person_max_mean"], default="person_max_mean")
    parser.add_argument("--sim-loss", choices=["cosine_squared", "pixel_mse"], default="cosine_squared")
    args = parser.parse_args()
    assert min(args.epochs, args.batch_size, args.workers) > 0
    loss_tag = args.det_loss + "_" + args.sim_loss
    tag = "yolov2_" + loss_tag + f"_e{args.epochs}_seed0"
    smoke, run = TASK / ("smoke_" + loss_tag), TASK / "runs" / tag
    metrics, attack = TASK / "metrics" / tag, TASK / "attack" / tag

    def execute(stage, script, arguments):
        log = TASK / (tag + "_" + stage + ".log")
        print("Running " + stage + "; log=" + str(log), flush=True)
        with log.open("a") as stream:
            subprocess.run([sys.executable, "-B", str(TASK / script), *map(str, arguments)],
                           cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)

    loss_args = ["--det-loss", args.det_loss, "--sim-loss", args.sim_loss]
    if not (smoke / "gradient_validation.json").exists():
        execute("smoke", "train_dap_objects.py", ["--output", smoke, "--device", args.device,
                "--batch-size", 2, "--workers", 0, "--smoke", *loss_args])
    assert json.loads((smoke / "gradient_validation.json").read_text())["passed"]
    if not (run / "provenance.json").exists():
        execute("training", "train_dap_objects.py", ["--output", run, "--device", args.device,
                "--epochs", args.epochs, "--batch-size", args.batch_size, "--workers", args.workers, *loss_args])
    manifest = json.loads((run / "manifest.json").read_text())
    assert json.loads((run / "status.json").read_text())["status"] == "complete"
    assert manifest["variant"] == loss_tag and manifest["implementation_choices"]["epochs"] == args.epochs
    if not (metrics / "validation.json").exists():
        execute("metrics", "evaluate_patch.py", ["--patch", run / "best.png", "--provenance", run / "provenance.json",
                "--output", metrics, "--device", args.device, "--workers", args.workers])
    if not (attack / "summary.json").exists():
        execute("attack", "evaluate_attack.py", ["--run", run, "--output", attack, "--device", args.device])
    validation = json.loads((metrics / "validation.json").read_text())
    assert validation["passed"] and validation["images"] == 288 and validation["targets"] == 589
    result = json.loads((attack / "summary.json").read_text())
    provenance = json.loads((run / "provenance.json").read_text())
    assert result["original_png_sha256"] == provenance["patch_sha256"]
    with (metrics / "summary.csv").open() as stream:
        summaries = list(csv.DictReader(stream))
    text = [f"已完成 DAP 论文解释版本 {loss_tag} 的 {args.epochs} 轮 YOLOv2 训练和全量评测。", "",
            "作者公开 DAP 实现尚未取得。person_max_mean 在每个 GT 人体框内选最高 person confidence，再逐人体→逐图平均；cosine_squared 保留印刷负平方余弦，pixel_mse 对应论文平方像素差的文字描述。这些解释分开记录，不能直接宣称作者原始实现。", "",
            "训练：614 图，416×416 输入，300×300 补丁，loss weights=1/4/0.5，Adam lr=0.001，seed=0。评测：288 图、589 人体，640×640 冻结协议，patch area=0.25，EOT 关闭，人体 ROI 逐人体→逐图平均。", "",
            "| 区域 | PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ |", "|---|---:|---:|---:|"]
    for row in summaries:
        text.append(f"| {row['region']} | {float(row['psnr_db_mean']):.4f} | {float(row['ssim_mean']):.6f} | {float(row['lpips_mean']):.6f} |")
    text.extend(["", "| 输入 | AP50 ↓ (%) | 条件 ASR ↑ (%) |", "|---|---:|---:|"])
    for key in ("clean", "natural_reference", "dap"):
        row = result[key]
        text.append(f"| {key} | {row['map50_pct']:.4f} | {100*row['conditional_asr']:.4f} |")
    text.extend(["", "攻击核验使用真实 INRIA GT，论文使用干净检测器预测作为参考，AP 数字不可直接对齐。外观指标不能单独证明人眼隐蔽性或有效攻击。", "",
                 f"训练目录：runs/{tag}/；指标：metrics/{tag}/；攻击核验：attack/{tag}/。"])
    reports = TASK / "reports"
    reports.mkdir(exist_ok=True)
    report = reports / (tag + ".md")
    report.write_text("\n".join(text)+"\n")
    (TASK / (tag + "_complete.json")).write_text(json.dumps({"complete": True, "variant": loss_tag,
            "report": str(report), "run": str(run), "metrics": str(metrics), "attack": str(attack)}, indent=2)+"\n")
    print("COMPLETE " + str(report), flush=True)


if __name__ == "__main__":
    main()
