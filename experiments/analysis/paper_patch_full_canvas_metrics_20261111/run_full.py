#!/usr/bin/env python3
"""Full-canvas PSNR/SSIM for the same paper PNG patches as the prior ROI evaluation."""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import shutil
import statistics
import sys
import time

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
ROI = ROOT / "experiments/analysis/paper_patch_roi_metrics_20261111"
PIXEL = ROOT / "experiments/analysis/p_series_advpatch_pnap_metrics_20261111"
BASE = ROOT / "experiments/baselines/tsea_nap_20260912"
CODE = ROOT / "experiments/baselines/yolov5-tsea-nap-20260912"
for key, leaf in {
    "TMPDIR": "tmp", "XDG_CACHE_HOME": "cache", "XDG_CONFIG_HOME": "config",
    "MPLCONFIGDIR": "mplconfig", "YOLOV5_CONFIG_DIR": "yolo_config",
    "YOLO_CONFIG_DIR": "yolo_config", "TORCH_HOME": "torch",
    "NUMBA_CACHE_DIR": "numba", "PIP_CACHE_DIR": "pip",
}.items():
    os.environ[key] = str(OUT / "runtime" / leaf)
os.environ.update(PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  OPENBLAS_NUM_THREADS="1", MPLBACKEND="Agg", YOLOv5_AUTOINSTALL="false",
                  GIT_OPTIONAL_LOCKS="0", PYTHONUNBUFFERED="1")
sys.dont_write_bytecode = True


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def read_csv(path):
    with Path(path).open() as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def measure_full(payload):
    sys.path.insert(0, str(PIXEL))
    from pixel_metrics import measure
    reference, candidates = payload
    assert reference.shape == (640, 640, 3)
    rows = []
    for method, candidate in candidates.items():
        assert candidate.shape == reference.shape
        values = measure(reference, candidate)
        assert all(math.isfinite(v) for v in values.values())
        rows.append({"method": method, "region": "full_canvas_640", **values})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if (OUT / "summary.csv").exists():
        raise SystemExit("Completed results exist; preserve them and use a separate directory.")
    for key in ["TMPDIR", "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "MPLCONFIGDIR", "YOLOV5_CONFIG_DIR", "TORCH_HOME"]:
        Path(os.environ[key]).mkdir(parents=True, exist_ok=True)
    # Reuse the existing font cache needed by check_dataset, avoiding any download.
    font = OUT / "runtime/yolo_config/Arial.ttf"
    if not font.exists():
        shutil.copyfile(ROI / "runtime/yolo_config/Arial.ttf", font)

    import numpy as np
    import PIL
    from PIL import Image
    import skimage
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity
    import torch
    sys.path.insert(0, str(CODE))
    from utils.dataloaders import create_dataloader
    from utils.general import check_dataset
    from utils.patch import apply_patch
    sys.path.insert(0, str(PIXEL))
    from pixel_metrics import SSIM_ARGS

    torch.set_num_threads(2)
    prior = read(ROI / "protocol.json")
    assert read(ROI / "validation.json")["passed"]
    for name, digest in prior["renderer_code_sha256"].items():
        assert sha(CODE / name) == digest
    assert sha(PIXEL / "pixel_metrics.py") == prior["metric_code_sha256"]
    assert sha(BASE / "dataset_audit.json") == prior["dataset_audit_sha256"]
    config = read(BASE / "manifest.json")
    population = read(BASE / "dataset_audit.json")["splits"]["val"]
    geometry = {r["image"]: r for r in read(ROI / "sample_manifest.json")}
    old_rows = {(r["image_id"], r["method"]): r for r in read_csv(ROI / "per_image.csv")}
    old_summary = {r["method"]: r for r in read_csv(ROI / "summary.csv")}
    assert len(population) == 288 and sum(r["targets"] for r in population) == 589
    patches = {}
    for method, artifact in prior["artifacts"].items():
        path = ROOT / artifact["path"]
        assert sha(path) == artifact["sha256"]
        with Image.open(path) as im:
            assert im.size == (288, 288) and im.mode == "RGB"
            pixels = np.array(im, dtype=np.uint8)
        patches[method] = torch.from_numpy(pixels.copy()).permute(2, 0, 1).contiguous().float().div(255)

    protocol = dict(prior)
    protocol.update({
        "reference": "same clean image, complete 640x640 canvas including gray padding",
        "region": "full_canvas_640",
        "psnr": "RGB data_range=1; -10 log10(mean squared pixel error), individually for each 640x640 image",
        "aggregation": "calculate each image score, then equally average the 288 images",
        "prior_roi_directory": str(ROI.relative_to(ROOT)),
        "prior_roi_protocol_sha256": sha(ROI / "protocol.json"),
        "prior_roi_per_image_sha256": sha(ROI / "per_image.csv"),
        "run_code_sha256": sha(__file__),
        "versions": {"numpy": np.__version__, "torch": torch.__version__, "skimage": skimage.__version__, "PIL": PIL.__version__},
        "ssim_border": "standard skimage valid-window mean (5-pixel boundary excluded); input is the full 640x640 canvas",
    })
    write_json(OUT / "protocol.json", protocol)
    _, dataset = create_dataloader(check_dataset(config["data_yaml"])["val"], 640, 1, 32,
                                   workers=0, shuffle=False, preprocess="advpatch")
    lookup = {path: i for i, path in enumerate(dataset.im_files)}
    assert set(lookup) == {r["image"] for r in population}
    pending, rows = deque(), []
    started = time.monotonic()

    def collect():
        future, common, hashes = pending.popleft()
        for result in future.result():
            method = result["method"]
            rows.append({**common, **result, "patch_sha256": prior["artifacts"][method]["sha256"],
                         "attacked_tensor_sha256": hashes[method]})

    with torch.inference_mode(), ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for i, sample in enumerate(population):
            assert sha(sample["image"]) == sample["image_sha256"]
            assert sha(sample["label"]) == sample["label_sha256"]
            image, targets, path, _ = dataset[lookup[sample["image"]]]
            assert path == sample["image"] and len(targets) == sample["targets"] and (targets[:, 1] == 0).all()
            clean = image.float().div(255).unsqueeze(0)
            reference = clean[0].permute(1, 2, 0).contiguous().numpy()
            clean_hash = hashlib.sha256(reference.tobytes()).hexdigest()
            g = geometry[path]
            assert clean_hash == g["clean_tensor_sha256"] and g["image_id"] == f"i{i:03d}"
            coverage = apply_patch(torch.zeros_like(clean), targets, torch.ones(3, 288, 288), 0.25).bool()
            assert int(coverage[0, 0].sum()) == g["patch_pixels"]
            candidates, hashes = {}, {}
            for method, patch in patches.items():
                attacked = apply_patch(clean, targets, patch, 0.25)
                assert torch.equal(attacked[~coverage], clean[~coverage])
                candidates[method] = attacked[0].permute(1, 2, 0).contiguous().numpy()
                hashes[method] = hashlib.sha256(candidates[method].tobytes()).hexdigest()
                old = old_rows[(g["image_id"], method)]
                assert hashes[method] == old["attacked_tensor_sha256"]
                assert clean_hash == old["clean_tensor_sha256"]
            common = {"image_id": g["image_id"], "image": Path(path).name, "clean_tensor_sha256": clean_hash}
            pending.append((pool.submit(measure_full, (reference, candidates)), common, hashes))
            if len(pending) >= args.workers * 2:
                collect()
            if (i + 1) % 24 == 0:
                print(f"Submitted {i+1}/288; elapsed={time.monotonic()-started:.1f}s", flush=True)
        while pending:
            collect()

    assert len(rows) == 864
    write_csv(OUT / "per_image.csv", rows)
    summary, comparison = [], []
    for method, artifact in prior["artifacts"].items():
        group = [r for r in rows if r["method"] == method]
        assert len(group) == 288 and len({r["image_id"] for r in group}) == 288
        item = {"method": method, "label": artifact["label"], "filename": Path(artifact["path"]).name,
                "region": "full_canvas_640", "images": 288, "persons": 589}
        for field in ["psnr_db", "ssim"]:
            values = np.array([r[field] for r in group], dtype=np.float64)
            item[field + "_mean"] = float(values.mean())
            item[field + "_sd"] = float(values.std(ddof=1))
        summary.append(item)
        comparison.append({"method": method, "filename": item["filename"],
                           "roi_psnr_db": float(old_summary[method]["psnr_db_mean"]),
                           "roi_ssim": float(old_summary[method]["ssim_mean"]),
                           "full_psnr_db": item["psnr_db_mean"], "full_ssim": item["ssim_mean"]})
    write_csv(OUT / "summary.csv", summary)
    write_csv(OUT / "roi_vs_full.csv", comparison)

    # Independently aggregate the saved CSV and verify full-image metrics from saved tensors.
    disk_rows = read_csv(OUT / "per_image.csv")
    aggregate_error = max(abs(statistics.mean(float(r[field]) for r in disk_rows if r["method"] == s["method"]) - s[field + "_mean"])
                          for s in summary for field in ["psnr_db", "ssim"])
    assert aggregate_error < 1e-12
    saved = np.load(ROI / "preview/first_image_tensors.npz")
    control_errors = []
    for method in patches:
        expected = next(r for r in rows if r["image_id"] == "i000" and r["method"] == method)
        reference, candidate = saved["clean"].astype(np.float64), saved[method].astype(np.float64)
        checks = {"psnr_db": peak_signal_noise_ratio(reference, candidate, data_range=1.0),
                  "ssim": structural_similarity(reference, candidate, **SSIM_ARGS)}
        control_errors.extend(abs(float(v) - expected[field]) for field, v in checks.items())
    assert max(control_errors) < 1e-12
    validation = {"passed": True, "images": 288, "person_boxes": 589, "patches": 3, "image_method_pairs": len(rows),
                  "all_image_label_patch_hashes_verified": True, "all_clean_tensors_equal_roi_run": True,
                  "all_attacked_tensors_equal_roi_run": True, "outside_patch_unchanged": True,
                  "independent_csv_aggregation_max_abs_error": aggregate_error,
                  "saved_tensor_metric_checks": len(control_errors), "saved_tensor_metric_max_abs_error": max(control_errors),
                  "elapsed_seconds": time.monotonic() - started,
                  "output_sha256": {name: sha(OUT / name) for name in ["per_image.csv", "summary.csv", "roi_vs_full.csv"]}}
    write_json(OUT / "validation.json", validation)
    lines = ["已完成三个论文 PNG 补丁在完整 640×640 画布上的 PSNR/SSIM 计算。", "",
             "使用 INRIA 全部 288 张测试图、589 个人体框。每个方法对应用户提供的一个 288×288 RGB PNG 补丁；先逐图计算完整画布分数，再对 288 张图等权平均。画布包含灰色 padding。", "",
             "| 方法 / 文件 | PSNR ↑（dB） | SSIM ↑ |", "|---|---:|---:|"]
    lines.extend(f"| {s['label']} | {s['psnr_db_mean']:.4f} | {s['ssim_mean']:.6f} |" for s in summary)
    lines += ["", "同一组输入在人体 ROI 与完整画布上的对照：", "",
              "| 文件 | 人体 ROI PSNR | 人体 ROI SSIM | 完整画布 PSNR | 完整画布 SSIM |", "|---|---:|---:|---:|---:|"]
    lines.extend(f"| {s['filename']} | {s['roi_psnr_db']:.4f} | {s['roi_ssim']:.6f} | {s['full_psnr_db']:.4f} | {s['full_ssim']:.6f} |" for s in comparison)
    lines += ["", "原图先以 RGB 127 灰色居中补成正方形，再用 PIL 双线性缩放到 640×640。补丁读取为 float32 RGB/255，从原始 288×288 直接双线性缩放至人体框 25% 面积的正方形，位于人体框中心，测试 EOT 关闭。", "",
              "PSNR/SSIM 在精确 float32 渲染张量转 float64 后计算，RGB data_range=1。SSIM 为 11×11 高斯窗口、sigma=1.5、RGB 通道平均、总体协方差，边缘按 skimage 标准有效窗口规则处理。", "",
              "所有 288 张干净图和 864 张贴图结果的张量哈希都与之前人体 ROI 评估一致；两次只改变指标计算区域。逐图结果、汇总和对照分别见 per_image.csv、summary.csv、roi_vs_full.csv。完整输入与版本信息见 protocol.json，验证见 validation.json。", "",
              "P 系列保留文件名标识。本结果描述这些论文 PNG 在当前冻结协议下的表现，不恢复旧 Table 5 未记录的实验设置。", "",
              "复现：在项目根目录运行 `experiments/analysis/psnr_ssim_five_20261018/.venv/bin/python -B experiments/analysis/paper_patch_full_canvas_metrics_20261111/run_full.py --workers 8`。脚本保护已有完整结果。"]
    (OUT / "report.md").write_text("\n".join(lines) + "\n")
    print("VALIDATION " + json.dumps(validation, ensure_ascii=False), flush=True)
    print("COMPLETE " + json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
