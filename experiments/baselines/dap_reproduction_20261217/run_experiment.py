#!/usr/bin/env python3
"""Run DAP gradient validation, full training and the frozen full-test metrics."""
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
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 1:
        parser.error("Budget and workers must be positive")
    smoke = TASK / "training_smoke"
    run = TASK / "runs/yolov2_seed0"
    metrics = TASK / "metrics/yolov2_seed0"

    def execute(name, script, arguments):
        log = TASK / (name + ".log")
        with log.open("a") as stream:
            command = [sys.executable, "-B", str(TASK / script), *map(str, arguments)]
            print("Running " + name + "; log=" + str(log), flush=True)
            subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)

    if not (smoke / "gradient_validation.json").exists():
        execute("training_smoke", "train_dap.py", ["--output", smoke, "--device", args.device,
                "--batch-size", 2, "--workers", 0, "--smoke"])
    assert json.loads((smoke / "gradient_validation.json").read_text())["passed"]
    assert json.loads((smoke / "status.json").read_text())["status"] == "smoke_complete"
    if not (run / "provenance.json").exists():
        execute("training", "train_dap.py", ["--output", run, "--device", args.device,
                "--epochs", args.epochs, "--batch-size", args.batch_size, "--workers", args.workers])
    assert json.loads((run / "status.json").read_text())["status"] == "complete"
    choices = json.loads((run / "manifest.json").read_text())["implementation_choices"]
    assert choices["epochs"] == args.epochs and choices["batch_size"] == args.batch_size
    if not (metrics / "validation.json").exists():
        execute("metrics", "evaluate_patch.py", ["--patch", run / "best.png", "--provenance", run / "provenance.json",
                "--output", metrics, "--device", args.device, "--workers", args.workers])
    validation = json.loads((metrics / "validation.json").read_text())
    assert validation["passed"] and not validation["smoke_only"] and validation["images"] == 288 and validation["targets"] == 589
    with (metrics / "summary.csv").open() as stream:
        summary = list(csv.DictReader(stream))
    report = ["已完成 DAP 论文方法的 YOLOv2 单模型复现和完整测试集隐蔽性指标计算。", "",
              "这是按 CVPR 2024 论文重写的实现。未找到作者公开代码；本次自然参考图、训练轮数、batch size、TV 归一化和 CT 具体采样规则由本次实验固定，并记录于 runs/yolov2_seed0/manifest.json。", "",
              f"训练：INRIA 614 图，{args.epochs} epochs，batch size {args.batch_size}，416×416 输入，300×300 补丁，Adam lr=0.001，seed=0；按训练总损失最小选择补丁。", "",
              "评测：288 图、589 个人体，统一 640×640 冻结贴图协议，每个人框的补丁面积比例 0.25，EOT 关闭。人体 ROI 先在图内平均，再对图片等权平均。", "",
              "| 区域 | PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ |", "|---|---:|---:|---:|"]
    for row in summary:
        label = "人体 ROI" if row["region"] == "person_roi_per_image" else "去除 padding 的有效整图"
        report.append(f"| {label} | {float(row['psnr_db_mean']):.4f} | {float(row['ssim_mean']):.6f} | {float(row['lpips_mean']):.6f} |")
    report.extend(["", "PSNR/SSIM/LPIPS 衡量与干净图的图像变化，不能单独证明人眼隐蔽性或攻击有效性。本次脚本尚不生成 AP/ASR；如用于论文对比，须补充攻击评估。", "",
                   "逐图、逐人体和协议文件位于 metrics/yolov2_seed0/；训练日志和最佳/最终补丁位于 runs/yolov2_seed0/。"])
    (TASK / "report.md").write_text("\n".join(report) + "\n")
    readme = TASK / "README.md"
    lines = readme.read_text().splitlines()
    lines = ["当前训练状态：200 轮训练和全部 288 图指标评测已完成；结果见 report.md。" if line.startswith("当前训练状态：") else line for line in lines]
    readme.write_text("\n".join(lines) + "\n")
    print("COMPLETE: " + str(TASK / "report.md"), flush=True)


if __name__ == "__main__":
    main()
