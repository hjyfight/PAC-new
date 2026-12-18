#!/usr/bin/env python3
"""Evaluate the three user-supplied paper PNG patches on INRIA Test288 person ROIs."""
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
import sys
import time

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
BASE = ROOT / "experiments/baselines/tsea_nap_20260912"
CODE = ROOT / "experiments/baselines/yolov5-tsea-nap-20260912"
PREVIOUS = ROOT / "experiments/analysis/p_series_advpatch_pnap_metrics_20261111"
METHODS = {
    "advpatch_paper": ("AdvPatch (paper raw.png)", "raw.png"),
    "p_series_59": ("P series (59_0.45.png)", "59_0.45.png"),
    "p_series_62": ("P series (62_0.419.png)", "62_0.419.png"),
}

for key, leaf in {
    "TMPDIR": "tmp", "XDG_CACHE_HOME": "cache", "XDG_CONFIG_HOME": "config",
    "MPLCONFIGDIR": "mplconfig", "YOLOV5_CONFIG_DIR": "yolo_config",
    "YOLO_CONFIG_DIR": "yolo_config", "TORCH_HOME": "torch",
    "NUMBA_CACHE_DIR": "numba", "PIP_CACHE_DIR": "pip",
}.items():
    os.environ[key] = str(OUT / "runtime" / leaf)
os.environ.update(PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1",
                  MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MPLBACKEND="Agg",
                  YOLOv5_AUTOINSTALL="false", GIT_OPTIONAL_LOCKS="0", PYTHONUNBUFFERED="1")
sys.dont_write_bytecode = True


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def write_csv(path, rows):
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def measure_rois(payload):
    import numpy as np
    sys.path.insert(0, str(PREVIOUS))
    from pixel_metrics import crop, measure
    reference, candidates, boxes, valid = payload
    image_rows, person_rows = [], []
    for key, candidate in candidates.items():
        local = []
        for index in valid:
            values = measure(crop(reference, boxes[index]), crop(candidate, boxes[index]))
            assert all(math.isfinite(v) for v in values.values()), (key, index)
            local.append(values)
            person_rows.append({"method": key, "person_index": index,
                                "roi_xyxy": json.dumps(boxes[index]), **values})
        assert local
        image_rows.append({"method": key, "region": "person_roi_per_image", "roi_count": len(local),
                           **{field: float(np.mean([r[field] for r in local]))
                              for field in ["psnr_db", "ssim", "mse"]}})
    return image_rows, person_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if (OUT / "summary.csv").exists():
        raise SystemExit("Completed results exist; preserve them and use a separate directory.")
    for key in ["TMPDIR", "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "MPLCONFIGDIR", "YOLOV5_CONFIG_DIR", "TORCH_HOME"]:
        Path(os.environ[key]).mkdir(parents=True, exist_ok=True)

    import numpy as np
    import PIL
    from PIL import Image
    import skimage
    import torch
    sys.path.insert(0, str(CODE))
    from utils.dataloaders import create_dataloader
    from utils.general import check_dataset
    from utils.patch import apply_patch
    sys.path.insert(0, str(PREVIOUS))
    from pixel_metrics import SSIM_ARGS, measure

    torch.set_num_threads(2)
    config = read(BASE / "manifest.json")
    renderer_hashes = {}
    for name in ["utils/dataloaders.py", "utils/patch.py", "utils/augmentations.py", "utils/general.py"]:
        renderer_hashes[name] = sha(CODE / name)
        assert renderer_hashes[name] == config["source_code_sha256"][name], name
    previous_geometry = {s["image"]: s for s in read(PREVIOUS / "sample_manifest.json")}
    audit = read(BASE / "dataset_audit.json")
    population = audit["splits"]["val"]
    assert audit["passed"] and len(population) == 288 and sum(s["targets"] for s in population) == 589
    for sample in population:
        assert sha(sample["image"]) == sample["image_sha256"]
        assert sha(sample["label"]) == sample["label_sha256"]

    patches, artifacts = {}, {}
    for key, (label, filename) in METHODS.items():
        path = ROOT / "article/images/main" / filename
        with Image.open(path) as im:
            assert im.mode == "RGB" and im.size == (288, 288)
            pixels = np.array(im, dtype=np.uint8)
        patches[key] = torch.from_numpy(pixels.copy()).permute(2, 0, 1).contiguous().float().div(255)
        artifacts[key] = {"label": label, "path": str(path.relative_to(ROOT)), "sha256": sha(path),
                          "width": 288, "height": 288, "mode": "RGB", "provenance": "user identified as paper patch"}

    protocol = {
        "date": "2026-11-11", "dataset": "INRIA official Test split (named val in local YAML)",
        "images": 288, "person_boxes": 589, "artifacts": artifacts,
        "reference": "same clean image, corresponding GT person ROI",
        "preprocess": config["pixel_pipeline"], "patch_area_fraction_of_person_box": 0.25,
        "placement": "square patch centered on each GT person box", "test_eot": False,
        "patch_input": "user PNG RGB uint8 / 255 -> float32; native 288x288; bilinear resize directly to placement size",
        "metric_input": "exact float32 rendered tensors promoted to float64, not exported PNG previews",
        "region": "all GT person ROIs; floor/ceil bounds clipped to 640; minimum width and height 11",
        "psnr": "RGB data_range=1; -10 log10(mean squared pixel error), individually for each ROI",
        "ssim_parameters": SSIM_ARGS,
        "aggregation": "average eligible person scores within each image, then equally average 288 images",
        "training_sources": "one user-supplied artifact per method; no six-source averaging",
        "metric_code_path": str((PREVIOUS / "pixel_metrics.py").relative_to(ROOT)),
        "metric_code_sha256": sha(PREVIOUS / "pixel_metrics.py"),
        "renderer_code_sha256": renderer_hashes, "dataset_audit_sha256": sha(BASE / "dataset_audit.json"),
        "run_code_sha256": sha(__file__),
        "versions": {"numpy": np.__version__, "torch": torch.__version__, "skimage": skimage.__version__, "PIL": PIL.__version__},
        "limitations": "Evaluation of supplied PNG artifacts under current frozen protocol; not a recovery of old Table 5's undocumented protocol. P1/P2 identities retained as filenames.",
    }
    write_json(OUT / "protocol.json", protocol)
    zero = np.zeros((16, 16, 3), dtype=np.float64)
    assert measure(zero, zero)["ssim"] == 1.0
    assert math.isinf(measure(zero, zero)["psnr_db"])
    assert abs(measure(zero, zero + 0.1)["psnr_db"] - 20.0) < 1e-10

    _, dataset = create_dataloader(check_dataset(config["data_yaml"])["val"], 640, 1, 32,
                                   workers=0, shuffle=False, preprocess="advpatch")
    lookup = {path: i for i, path in enumerate(dataset.im_files)}
    assert set(lookup) == {s["image"] for s in population}
    started = time.monotonic()
    pending, image_rows, person_rows, geometry = deque(), [], [], []

    def collect():
        future, common, hashes = pending.popleft()
        images, persons = future.result()
        for row in images:
            image_rows.append({**common, **row, "patch_sha256": artifacts[row["method"]]["sha256"],
                               "attacked_tensor_sha256": hashes[row["method"]]})
        for row in persons:
            person_rows.append({**common, **row, "patch_sha256": artifacts[row["method"]]["sha256"]})

    with torch.inference_mode(), ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for i, sample in enumerate(population):
            image, targets, path, _ = dataset[lookup[sample["image"]]]
            assert path == sample["image"] and len(targets) == sample["targets"] and (targets[:, 1] == 0).all()
            clean = image.float().div(255).unsqueeze(0)
            reference = clean[0].permute(1, 2, 0).contiguous().numpy()
            boxes = []
            for row in targets:
                xc, yc, width, height = (row[2:6] * 640).tolist()
                boxes.append([max(0, math.floor(xc - width / 2)), max(0, math.floor(yc - height / 2)),
                              min(640, math.ceil(xc + width / 2)), min(640, math.ceil(yc + height / 2))])
            valid = [j for j, (x0, y0, x1, y1) in enumerate(boxes) if min(x1-x0, y1-y0) >= 11]
            clean_hash = hashlib.sha256(reference.tobytes()).hexdigest()
            previous = previous_geometry[path]
            assert clean_hash == previous["clean_tensor_sha256"]
            assert boxes == previous["person_rois"] and valid == previous["valid_roi_ids"]
            coverage = apply_patch(torch.zeros_like(clean), targets, torch.ones(3, 288, 288), 0.25).bool()
            assert int(coverage[0, 0].sum()) == previous["patch_pixels"]
            candidates, hashes = {}, {}
            for key, patch in patches.items():
                attacked = apply_patch(clean, targets, patch, 0.25)
                assert torch.equal(attacked[~coverage], clean[~coverage])
                candidates[key] = attacked[0].permute(1, 2, 0).contiguous().numpy()
                hashes[key] = hashlib.sha256(candidates[key].tobytes()).hexdigest()
            common = {"image_id": f"i{i:03d}", "image": Path(path).name, "clean_tensor_sha256": clean_hash}
            future = pool.submit(measure_rois, (reference, candidates, boxes, valid))
            pending.append((future, common, hashes))
            geometry.append({**sample, **common, "image": path, "person_rois": boxes, "valid_roi_ids": valid,
                             "patch_pixels": int(coverage[0, 0].sum())})
            if i == 0:
                preview = OUT / "preview"
                preview.mkdir(exist_ok=True)
                x0, y0, x1, y1 = boxes[valid[0]]
                np.savez_compressed(preview / "first_image_tensors.npz", clean=reference, **candidates)
                for key, pixels in {"clean": reference, **candidates}.items():
                    Image.fromarray(np.rint(pixels[y0:y1, x0:x1].clip(0, 1) * 255).astype(np.uint8)).save(preview / f"first_person_{key}.png")
            if len(pending) >= args.workers * 2:
                collect()
            if (i + 1) % 24 == 0:
                print(f"Submitted {i+1}/288; elapsed={time.monotonic()-started:.1f}s", flush=True)
        while pending:
            collect()

    assert len(image_rows) == 288 * 3 and len(person_rows) == 589 * 3
    write_csv(OUT / "per_image.csv", image_rows)
    write_csv(OUT / "per_person.csv", person_rows)
    write_json(OUT / "sample_manifest.json", geometry)
    summary = []
    for key, (label, filename) in METHODS.items():
        selected = [r for r in image_rows if r["method"] == key]
        assert len(selected) == 288
        summary.append({"method": key, "label": label, "filename": filename, "region": "person_roi_per_image",
                        "images": 288, "persons": 589,
                        **{f"{field}_{suffix}": float(getattr(np, operation)([r[field] for r in selected], **kwargs))
                           for field in ["psnr_db", "ssim"]
                           for suffix, operation, kwargs in [("mean", "mean", {}), ("sd", "std", {"ddof": 1})]}})
    write_csv(OUT / "summary.csv", summary)
    paired = []
    reference_rows = {r["image_id"]: r for r in image_rows if r["method"] == "advpatch_paper"}
    for key in ["p_series_59", "p_series_62"]:
        selected = [r for r in image_rows if r["method"] == key]
        for field in ["psnr_db", "ssim"]:
            delta = np.array([r[field] - reference_rows[r["image_id"]][field] for r in selected])
            rng = np.random.default_rng(20261111)
            draws = delta[rng.integers(0, len(delta), size=(2000, len(delta)))].mean(axis=1)
            low, high = np.quantile(draws, [0.025, 0.975])
            paired.append({"method": key, "reference": "advpatch_paper", "metric": field,
                           "delta_mean": float(delta.mean()), "ci95_low": float(low), "ci95_high": float(high),
                           "images": 288, "bootstrap_draws": 2000, "bootstrap_seed": 20261111})
    write_csv(OUT / "paired_differences.csv", paired)
    write_json(OUT / "validation.json", {
        "passed": True, "images": 288, "person_boxes": 589, "eligible_person_rois": 589, "excluded_rois": 0,
        "image_method_pairs": len(image_rows), "person_method_pairs": len(person_rows),
        "all_image_label_hashes_verified": True, "clean_tensors_equal_previous_evaluation": True,
        "roi_geometry_equal_previous_evaluation": True, "patch_support_equal_previous_evaluation": True,
        "outside_patch_unchanged": True, "metric_self_controls_passed": True,
        "elapsed_seconds": time.monotonic() - started,
        "output_sha256": {name: sha(OUT / name) for name in ["per_image.csv", "per_person.csv", "summary.csv", "paired_differences.csv"]},
    })
    lines = ["已完成论文 PNG 补丁的人体 ROI PSNR/SSIM 计算。", "",
             "INRIA Test288（本地目录名 val），589 个人体框，全部有效。每张图内平均所有人体 ROI，再对 288 张图等权平均。每个方法只使用用户提供的一个补丁，不做六来源平均。", "",
             "| 方法 / 文件 | PSNR ↑（dB） | SSIM ↑ |", "|---|---:|---:|"]
    lines.extend(f"| {r['label']} | {r['psnr_db_mean']:.4f} | {r['ssim_mean']:.6f} |" for r in summary)
    lines += ["", "原始补丁均为 288×288 RGB PNG。以 PNG 像素 /255 读取，不预缩放为 300×300；冻结贴图器直接双线性缩放到各人框的贴图大小。位置为每个人框中心，面积为人框面积的 25%，测试 EOT 关闭。", "",
              "先将干净图灰色补齐正方形并缩放到 640×640 以保持已有贴图协议，然后仅在对应 GT 人体 ROI 上计算指标；不是对完整画布、纯补丁纹理或任意背景进行比较。PSNR/SSIM 使用精确 float32 渲染张量转 float64，data_range=1。SSIM 为 11×11 高斯窗口、sigma=1.5、RGB 通道平均、总体协方差。", "",
              "P 系列用文件名区分；用户尚未逐一确认 P1/P2 对应关系。本结果只描述所提供的 PNG 在当前统一协议下的表现，不构成旧 Table 5 的同条件复算。", "",
              "逐图结果见 per_image.csv，逐人体见 per_person.csv，方法均值见 summary.csv。paired_differences.csv 为相对 raw.png 的逐图配对差及图片 bootstrap 95% 区间（2000 次，seed=20261111），不包含训练随机性或场景聚类。原文件哈希、实现版本及参数见 protocol.json，检查结果见 validation.json。", "",
              "复现：从项目根目录运行 `experiments/analysis/psnr_ssim_five_20261018/.venv/bin/python -B experiments/analysis/paper_patch_roi_metrics_20261111/run_roi.py --workers 8`。脚本保护已有完整结果。"]
    (OUT / "report.md").write_text("\n".join(lines) + "\n")
    print("COMPLETE " + json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
