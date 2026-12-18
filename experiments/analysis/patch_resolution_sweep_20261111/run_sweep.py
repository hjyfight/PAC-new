#!/usr/bin/env python3
"""Evaluate paper and trained AdvPatch/P-series at smaller full-canvas resolutions."""
import argparse
from collections import defaultdict, deque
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
TRAINED = ROOT / "experiments/analysis/p_series_advpatch_pnap_metrics_20261111"
PAPER = ROOT / "experiments/analysis/paper_patch_full_canvas_metrics_20261111"
BASE = ROOT / "experiments/baselines/tsea_nap_20260912"
CODE = ROOT / "experiments/baselines/yolov5-tsea-nap-20260912"
SOURCES = ["yolov2", "yolov3", "yolov4", "yolov5s", "yolov5m", "fasterrcnn"]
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


def read_csv(path):
    with Path(path).open() as stream:
        return list(csv.DictReader(stream))


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def score(payload):
    sys.path.insert(0, str(TRAINED))
    from pixel_metrics import measure
    reference, candidates, resolution = payload
    assert reference.shape == (resolution, resolution, 3)
    results = []
    for method, candidate in candidates.items():
        assert candidate.shape == reference.shape
        values = measure(reference, candidate)
        assert all(math.isfinite(v) for v in values.values())
        results.append({"method": method, **values})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=[512, 416, 320])
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    assert len(args.sizes) == len(set(args.sizes)) and all(32 <= s < 640 and s % 32 == 0 for s in args.sizes)
    if (OUT / "summary.csv").exists():
        raise SystemExit("Completed results exist; preserve them and use a separate directory.")
    for key in ["TMPDIR", "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "MPLCONFIGDIR", "YOLOV5_CONFIG_DIR", "TORCH_HOME"]:
        Path(os.environ[key]).mkdir(parents=True, exist_ok=True)
    (OUT / "per_resolution").mkdir(exist_ok=True)
    font = OUT / "runtime/yolo_config/Arial.ttf"
    if not font.exists():
        shutil.copyfile(PAPER / "runtime/yolo_config/Arial.ttf", font)

    import numpy as np
    import PIL
    from PIL import Image
    import skimage
    import torch
    sys.path.insert(0, str(CODE))
    from utils.dataloaders import create_dataloader
    from utils.general import check_dataset
    from utils.patch import apply_patch, load_patch
    sys.path.insert(0, str(TRAINED))
    from pixel_metrics import SSIM_ARGS, measure

    torch.set_num_threads(2)
    tp, pp = read(TRAINED / "protocol.json"), read(PAPER / "protocol.json")
    assert read(TRAINED / "validation.json")["passed"] and read(PAPER / "validation.json")["passed"]
    for name, digest in pp["renderer_code_sha256"].items():
        assert sha(CODE / name) == digest
    assert sha(TRAINED / "pixel_metrics.py") == pp["metric_code_sha256"]
    assert pp["ssim_parameters"] == tp["ssim_parameters"] == SSIM_ARGS
    assert sha(BASE / "dataset_audit.json") == pp["dataset_audit_sha256"] == tp["dataset_audit_sha256"]
    config = read(BASE / "manifest.json")
    population = read(BASE / "dataset_audit.json")["splits"]["val"]
    assert len(population) == 288 and sum(r["targets"] for r in population) == 589
    for sample in population:
        assert sha(sample["image"]) == sample["image_sha256"]
        assert sha(sample["label"]) == sample["label_sha256"]

    artifacts, patches = {"paper": {}}, {"paper": {}}
    for method, artifact in pp["artifacts"].items():
        path = ROOT / artifact["path"]
        assert sha(path) == artifact["sha256"]
        with Image.open(path) as im:
            assert im.mode == "RGB" and im.size == (288, 288)
            pixels = np.array(im, dtype=np.uint8)
        patches["paper"][method] = torch.from_numpy(pixels.copy()).permute(2, 0, 1).contiguous().float().div(255)
        artifacts["paper"][method] = {**artifact, "group": "paper_png"}
    for source in SOURCES:
        artifacts[source], patches[source] = {}, {}
        for method in ["advpatch", "p1", "p2"]:
            artifact = tp["artifacts"][source][method]
            path = ROOT / artifact["path"]
            assert sha(path) == artifact["sha256"]
            patch = load_patch(path)
            assert patch.shape == (3, 300, 300) and patch.isfinite().all()
            assert 0 <= patch.min() <= patch.max() <= 1
            patches[source][method] = patch
            artifacts[source][method] = {**artifact, "group": "trained", "label": tp["methods"][method],
                                         "width": 300, "height": 300}
    assert sum(map(len, patches.values())) == 21

    baseline = []
    def baseline_row(row, source, group):
        method = row["method"]
        assert row["patch_sha256"] == artifacts[source][method]["sha256"]
        return {"resolution": 640, "group": group, "source": source, "image_id": row["image_id"],
                "image": row["image"], "clean_tensor_sha256": row["clean_tensor_sha256"], "method": method,
                **{field: float(row[field]) for field in ["psnr_db", "ssim", "mse"]},
                "patch_sha256": row["patch_sha256"], "attacked_tensor_sha256": row["attacked_tensor_sha256"]}
    for row in read_csv(PAPER / "per_image.csv"):
        assert row["region"] == "full_canvas_640"
        baseline.append(baseline_row(row, "paper", "paper_png"))
    for row in read_csv(TRAINED / "per_image.csv"):
        if row["region"] == "full_canvas_640" and row["method"] in ["advpatch", "p1", "p2"]:
            baseline.append(baseline_row(row, row["source"], "trained"))
    assert len(baseline) == 288 * 21
    baseline_lookup = {(r["source"], r["method"], r["image_id"]): r for r in baseline}
    protocol = {
        "date": "2026-11-11", "dataset": "INRIA official Test288 (local val), 589 person boxes",
        "new_resolutions": args.sizes, "reference_resolution": 640, "artifacts": artifacts,
        "region": "full square canvas including gray padding", "reference": "same clean image",
        "preprocess": "PIL RGB original -> center pad original resolution to square with RGB127 -> PIL bilinear resize to target resolution",
        "rendering_order": "resize clean scene to target resolution; resize each native patch directly to its target placement size; paste",
        "patch_area_fraction_of_person_box": 0.25, "placement": "center of every GT person box", "test_eot": False,
        "patch_input": "paper: native 288x288 PNG RGB/255; trained: exact 300x300 tensors from existing best checkpoints",
        "metric_input": "rendered float32 tensors promoted to float64; RGB data_range=1",
        "ssim_parameters": SSIM_ARGS, "ssim_border": "standard skimage valid-window mean; 5-pixel border excluded at each resolution",
        "aggregation": "per-image metric then mean of 288 images; trained overall additionally averages six fixed training sources equally",
        "trained_selection": "same best-by-training-loss artifacts as the current evaluation, not obj-only retraining",
        "metric_code_sha256": sha(TRAINED / "pixel_metrics.py"), "renderer_code_sha256": pp["renderer_code_sha256"],
        "dataset_audit_sha256": sha(BASE / "dataset_audit.json"), "run_code_sha256": sha(__file__),
        "baseline_files": {str(p.relative_to(ROOT)): sha(p) for p in [PAPER / "protocol.json", PAPER / "per_image.csv", TRAINED / "protocol.json", TRAINED / "per_image.csv"]},
        "versions": {"numpy": np.__version__, "torch": torch.__version__, "PIL": PIL.__version__, "skimage": skimage.__version__},
        "interpretation": "resolution sensitivity; interpolation and the fixed 11-pixel SSIM window change with image scale",
    }
    protocol_hash = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    write_json(OUT / "protocol.json", protocol)
    write_csv(OUT / "per_resolution/640.csv", baseline)
    data_path = check_dataset(config["data_yaml"])["val"]

    def dataset_for(resolution):
        _, dataset = create_dataloader(data_path, resolution, 1, 32, workers=0, shuffle=False, preprocess="advpatch")
        lookup = {path: i for i, path in enumerate(dataset.im_files)}
        assert set(lookup) == {s["image"] for s in population}
        return dataset, lookup

    # Check all 21 artifacts against the existing 640 result on the first image.
    dataset, lookup = dataset_for(640)
    image, targets, path, _ = dataset[lookup[population[0]["image"]]]
    clean = image.float().div(255).unsqueeze(0)
    reference = clean[0].permute(1, 2, 0).contiguous().numpy()
    clean_hash = hashlib.sha256(reference.tobytes()).hexdigest()
    baseline_errors = []
    with torch.inference_mode():
        for source, methods in patches.items():
            for method, patch in methods.items():
                attacked = apply_patch(clean, targets, patch, 0.25)[0].permute(1, 2, 0).contiguous().numpy()
                old = baseline_lookup[source, method, "i000"]
                assert clean_hash == old["clean_tensor_sha256"]
                assert hashlib.sha256(attacked.tobytes()).hexdigest() == old["attacked_tensor_sha256"]
                values = measure(reference, attacked)
                baseline_errors.extend(abs(values[field] - old[field]) for field in ["psnr_db", "ssim"])
    assert max(baseline_errors) < 1e-12
    write_json(OUT / "baseline_validation.json", {"passed": True, "artifacts_checked": 21,
                                                   "tensor_hashes_exact": True, "metric_checks": len(baseline_errors),
                                                   "metric_max_abs_error": max(baseline_errors)})
    print("640 baseline validated: 21 artifacts, identical render hashes and 42 metric values", flush=True)

    all_rows = list(baseline)
    started = time.monotonic()
    geometry = []
    with torch.inference_mode(), ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for resolution in args.sizes:
            output = OUT / "per_resolution" / f"{resolution}.csv"
            checkpoint = output.with_suffix(".complete.json")
            if checkpoint.exists():
                record = read(checkpoint)
                assert record["protocol_hash"] == protocol_hash and record["csv_sha256"] == sha(output)
                loaded = read_csv(output)
                for row in loaded:
                    row["resolution"] = int(row["resolution"])
                    for field in ["psnr_db", "ssim", "mse"]:
                        row[field] = float(row[field])
                all_rows.extend(loaded)
                geometry.extend(read(output.with_suffix(".geometry.json")))
                print(f"Resumed {resolution}", flush=True)
                continue
            dataset, lookup = dataset_for(resolution)
            pending, rows, local_geometry = deque(), [], []

            def collect():
                future, common, hashes = pending.popleft()
                for result in future.result():
                    method = result["method"]
                    rows.append({**common, **result, "patch_sha256": artifacts[common["source"]][method]["sha256"],
                                 "attacked_tensor_sha256": hashes[method]})

            for i, sample in enumerate(population):
                image, targets, path, _ = dataset[lookup[sample["image"]]]
                assert path == sample["image"] and len(targets) == sample["targets"] and (targets[:, 1] == 0).all()
                clean = image.float().div(255).unsqueeze(0)
                assert tuple(clean.shape) == (1, 3, resolution, resolution)
                reference = clean[0].permute(1, 2, 0).contiguous().numpy()
                clean_hash = hashlib.sha256(reference.tobytes()).hexdigest()
                coverage = apply_patch(torch.zeros_like(clean), targets, torch.ones(3, 288, 288), 0.25).bool()
                local_geometry.append({"resolution": resolution, "image_id": f"i{i:03d}", "image": path,
                                       "targets": len(targets), "normalized_targets": targets.tolist(),
                                       "patch_pixels": int(coverage[0, 0].sum()), "clean_tensor_sha256": clean_hash})
                for source, methods in patches.items():
                    candidates, hashes = {}, {}
                    for method, patch in methods.items():
                        attacked = apply_patch(clean, targets, patch, 0.25)
                        assert torch.equal(attacked[~coverage], clean[~coverage])
                        candidates[method] = attacked[0].permute(1, 2, 0).contiguous().numpy()
                        hashes[method] = hashlib.sha256(candidates[method].tobytes()).hexdigest()
                    common = {"resolution": resolution, "group": "paper_png" if source == "paper" else "trained",
                              "source": source, "image_id": f"i{i:03d}", "image": Path(path).name, "clean_tensor_sha256": clean_hash}
                    pending.append((pool.submit(score, (reference, candidates, resolution)), common, hashes))
                    if len(pending) >= args.workers * 2:
                        collect()
                if (i + 1) % 24 == 0:
                    elapsed = time.monotonic() - started
                    print(f"{resolution}: {i+1}/288 images, 21 patches; total elapsed={elapsed:.1f}s", flush=True)
                    write_json(OUT / "status.json", {"status": "running", "resolution": resolution,
                                                     "images_submitted": i+1, "elapsed_seconds": elapsed})
            while pending:
                collect()
            assert len(rows) == 288 * 21
            write_csv(output, rows)
            write_json(output.with_suffix(".geometry.json"), local_geometry)
            write_json(checkpoint, {"protocol_hash": protocol_hash, "csv_sha256": sha(output), "image_method_pairs": len(rows)})
            all_rows.extend(rows)
            geometry.extend(local_geometry)
            print(f"Completed {resolution}", flush=True)

    sizes = [640] + args.sizes
    assert len(all_rows) == len(sizes) * 288 * 21
    write_csv(OUT / "per_image.csv", all_rows)
    write_json(OUT / "sample_geometry.json", geometry)
    groups = defaultdict(list)
    for row in all_rows:
        groups[row["resolution"], row["source"], row["method"]].append(row)
    by_source, summary = [], []
    for (resolution, source, method), rows in groups.items():
        assert len(rows) == 288 and len({r["image_id"] for r in rows}) == 288
        by_source.append({"resolution": resolution, "group": rows[0]["group"], "source": source,
                          "method": method, "label": artifacts[source][method]["label"], "images": 288,
                          **{field + "_mean": float(np.mean([r[field] for r in rows])) for field in ["psnr_db", "ssim"]}})
    for resolution in sizes:
        for source in ["paper", "six_sources_mean", "yolov5s"]:
            methods = list(artifacts["paper"]) if source == "paper" else ["advpatch", "p1", "p2"]
            for method in methods:
                source_rows = [r for r in by_source if r["resolution"] == resolution and r["method"] == method
                               and (r["source"] in SOURCES if source == "six_sources_mean" else r["source"] == source)]
                assert len(source_rows) == (6 if source == "six_sources_mean" else 1)
                summary.append({"resolution": resolution, "group": "paper_png" if source == "paper" else "trained",
                                "source": source, "method": method, "label": source_rows[0]["label"],
                                "images": 288, "sources": len(source_rows),
                                **{field + "_mean": float(np.mean([r[field + "_mean"] for r in source_rows]))
                                   for field in ["psnr_db", "ssim"]}})
    write_csv(OUT / "summary_by_source.csv", by_source)
    write_csv(OUT / "summary.csv", summary)

    # Verify serialized results independently using standard-library means.
    disk_groups = defaultdict(list)
    for row in read_csv(OUT / "per_image.csv"):
        disk_groups[int(row["resolution"]), row["source"], row["method"]].append(row)
    errors = []
    for item in summary:
        selected_sources = SOURCES if item["source"] == "six_sources_mean" else [item["source"]]
        for field in ["psnr_db", "ssim"]:
            value = statistics.mean(statistics.mean(float(r[field]) for r in disk_groups[item["resolution"], source, item["method"]])
                                    for source in selected_sources)
            errors.append(abs(value - item[field + "_mean"]))
    assert max(errors) < 1e-12
    validation = {"passed": True, "resolutions": sizes, "images_per_artifact": 288, "person_boxes": 589,
                  "paper_artifacts": 3, "trained_artifacts": 18, "new_image_method_pairs": len(args.sizes) * 288 * 21,
                  "reused_640_image_method_pairs": len(baseline), "all_image_label_patch_hashes_verified": True,
                  "outside_patch_unchanged": True, "baseline_validation": read(OUT / "baseline_validation.json"),
                  "independent_aggregation_max_abs_error": max(errors), "elapsed_seconds": time.monotonic() - started,
                  "output_sha256": {name: sha(OUT / name) for name in ["per_image.csv", "summary.csv", "summary_by_source.csv"]}}
    write_json(OUT / "validation.json", validation)
    lookup_summary = {(r["resolution"], r["source"], r["method"]): r for r in summary}
    lines = ["已完成论文补丁与当前训练版补丁的完整画布尺寸对照。", "",
             "全部使用 INRIA Test288、589 人体框；新算 512、416、320 三档，640 引用已核验的完整画布逐图结果。补丁占人体框面积 25%，包含灰色 padding。", "",
             "论文输入是用户给定的三个 288×288 PNG。训练版是此前主表按训练损失选择的 best：六个训练来源各有 AdvPatch、PAC-P1、PAC-P2，共 18 个 300×300 张量。来源不是随机训练种子。", "",
             "每个表格单元格为 PSNR（dB） / SSIM。训练版主结果对六个固定训练来源等权平均。", ""]
    def table(source):
        local = [r for r in summary if r["resolution"] == 640 and r["source"] == source]
        result = ["| 方法 | " + " | ".join(f"{s}×{s}" for s in sizes) + " |", "|---|" + "---:|" * len(sizes)]
        for r in local:
            values = [lookup_summary[s, source, r["method"]] for s in sizes]
            result.append("| " + r["label"] + " | " + " | ".join(f"{v['psnr_db_mean']:.4f} / {v['ssim_mean']:.6f}" for v in values) + " |")
        return result
    lines += ["论文 PNG：", ""] + table("paper")
    lines += ["", "训练版六来源均值：", ""] + table("six_sources_mean")
    lines += ["", "训练版 YOLOv5s 单独结果：", ""] + table("yolov5s")
    lines += ["", "每一尺寸均从原始图开始：RGB127 居中补成正方形后双线性缩放，再把补丁原始像素直接缩放至当前分辨率的贴图大小。所有方法共享相同几何、干净参考和预处理。指标使用精确 float32 渲染张量转 float64。PSNR data_range=1；SSIM 的 11×11 高斯窗口（sigma=1.5）保持不变，采用标准有效窗口平均及 RGB 通道平均。", "",
              "这些是尺寸敏感性结果。缩小尺寸会改变图像插值、补丁边缘取整以及 SSIM 窗口相对于图像的范围，不能将不同尺寸下的分数变化单独解释为补丁质量改变。", "",
              "summary.csv 为论文、训练版六来源均值和 YOLOv5s 汇总；summary_by_source.csv 包含全部六来源；per_image.csv 包含逐图结果；protocol.json 记录原始路径、哈希和参数；validation.json 记录一致性检查。", "",
              "复现：`experiments/analysis/psnr_ssim_five_20261018/.venv/bin/python -B experiments/analysis/patch_resolution_sweep_20261111/run_sweep.py --sizes 512 416 320 --workers 8`。脚本保护完整结果，支持按尺寸恢复已完成部分。"]
    (OUT / "report.md").write_text("\n".join(lines) + "\n")
    write_json(OUT / "status.json", {"status": "complete", "elapsed_seconds": time.monotonic() - started})
    print("COMPLETE " + json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
