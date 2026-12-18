#!/usr/bin/env python3
"""Evaluate frozen PAC-P1/P2, AdvPatch and PNAP on INRIA Test288."""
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
PILOT = ROOT / "experiments/analysis/psnr_ssim_five_20261018"
BASE = ROOT / "experiments/baselines/tsea_nap_20260912"
CODE = ROOT / "experiments/baselines/yolov5-tsea-nap-20260912"
METHODS = ["advpatch", "p1", "p2", "pnap"]
LABELS = {"advpatch": "AdvPatch", "p1": "PAC-P1", "p2": "PAC-P2", "pnap": "PNAP-YOLO"}
ORDER = ["yolov2", "yolov3", "yolov4", "yolov5s", "yolov5m", "fasterrcnn"]
REGIONS = ["full_canvas_640", "content_rect", "person_roi_per_image"]
FIELDS = ["psnr_db", "ssim", "lpips"]

# Every writable runtime path is inside this experiment directory.
for key, leaf in {"TMPDIR": "tmp", "XDG_CACHE_HOME": "cache", "XDG_CONFIG_HOME": "config",
                  "MPLCONFIGDIR": "mplconfig", "YOLOV5_CONFIG_DIR": "yolo_config",
                  "YOLO_CONFIG_DIR": "yolo_config", "TORCH_HOME": "torch",
                  "NUMBA_CACHE_DIR": "numba", "PIP_CACHE_DIR": "pip"}.items():
    os.environ[key] = str(OUT / "runtime" / leaf)
os.environ.update(PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  OPENBLAS_NUM_THREADS="1", MPLBACKEND="Agg", YOLOv5_AUTOINSTALL="false",
                  GIT_OPTIONAL_LOCKS="0", PYTHONUNBUFFERED="1")
sys.dont_write_bytecode = True


def sha(path):
    with Path(path).open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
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


def relative(path):
    return str(Path(path).relative_to(ROOT))


def emit(message):
    print(message, flush=True)
    with (OUT / "run.log").open("a") as stream:
        stream.write(message + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Validate against all five existing pilot images")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    for key in ["TMPDIR", "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "MPLCONFIGDIR", "YOLOV5_CONFIG_DIR", "TORCH_HOME"]:
        Path(os.environ[key]).mkdir(parents=True, exist_ok=True)
    if not args.smoke and (OUT / "summary.csv").exists():
        raise SystemExit("Completed results exist; preserve them and use a new output directory.")

    import numpy as np
    import PIL
    from PIL import Image
    import scipy
    import skimage
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, str(PILOT / ".deps"))
    import lpips
    sys.path.insert(0, str(CODE))
    from utils.dataloaders import create_dataloader
    from utils.general import check_dataset
    from utils.patch import apply_patch, load_patch, recolor, BASE_COLORS
    from pixel_metrics import SSIM_ARGS, measure, measure_image

    # Match the pilot's CPU bilinear interpolation implementation exactly.
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    # The original LPIPS run used PyTorch's default cuDNN TF32 setting.
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    device = torch.device(args.device)
    config = read(BASE / "manifest.json")
    for name in ["utils/dataloaders.py", "utils/patch.py", "utils/augmentations.py", "utils/general.py"]:
        assert sha(CODE / name) == config["source_code_sha256"][name], name
    audit = read(BASE / "dataset_audit.json")
    population = audit["splits"]["val"]
    assert audit["passed"] and len(population) == 288 and sum(p["targets"] for p in population) == 589
    for sample in population:
        assert sha(sample["image"]) == sample["image_sha256"]
        assert sha(sample["label"]) == sample["label_sha256"]

    matrix = read(BASE / "matrix_results.json")["comparison_best"]
    artifacts, patches = {}, {}
    for source in ORDER:
        artifacts[source], patches[source] = {}, {}
        for key in METHODS[:3]:
            cell = matrix[key]["cells"][source][source]
            artifacts[source][key] = {"path": relative(cell["patch_path"]), "sha256": cell["patch_sha256"],
                                      "existing_wb_map50_pct": cell["map50_pct"], "selection": "best_by_training_loss"}
    with (ROOT / "experiments/baselines/pnap_yolo_20261102/tables/comparison.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["checkpoint"] == "best" and row["source"] == row["target"]:
                raw = read(row["metrics_file"])
                artifacts[row["source"]]["pnap"] = {"path": relative(raw["patch"]), "sha256": raw["patch_sha256"],
                                                     "existing_wb_map50_pct": raw["map50_pct"], "selection": "best_by_training_loss"}
    recolor_errors = {}
    for source in ORDER:
        for key in METHODS:
            item = artifacts[source][key]
            assert sha(ROOT / item["path"]) == item["sha256"]
            patch = load_patch(ROOT / item["path"])
            assert patch.shape == (3, 300, 300) and patch.isfinite().all()
            assert 0 <= patch.min() <= patch.max() <= 1
            patches[source][key] = patch
        for key, palette in [("p1", "bc1"), ("p2", "bc2")]:
            error = float((recolor(patches[source]["advpatch"], BASE_COLORS[palette]) - patches[source][key]).abs().max())
            assert error < 2e-7, (source, key, error)
            recolor_errors[source + "/" + key] = error

    backbone = OUT / "runtime/torch/hub/checkpoints/alexnet-owt-7be5be79.pth"
    assert backbone.exists(), f"Place the existing pretrained AlexNet at {backbone}"
    learned = PILOT / ".deps/lpips/weights/v0.1/alex.pth"
    model = lpips.LPIPS(net="alex", version="0.1", spatial=False, model_path=str(learned), verbose=False).to(device).eval()
    config_record = {"status": "frozen_protocol", "date": "2026-11-11", "methods": LABELS,
                     "sources": ORDER, "images_per_source": 288, "targets_per_source": 589,
                     "artifacts": artifacts, "dataset_audit_sha256": sha(BASE / "dataset_audit.json"),
                     "renderer_code_sha256": {n: sha(CODE / n) for n in ["utils/patch.py", "utils/dataloaders.py"]},
                     "preprocess": config["pixel_pipeline"], "patch_area_fraction": 0.25, "test_eot": False,
                     "reference": "same clean image", "metric_input": "exact rendered float32 RGB tensors; PSNR/SSIM promoted to float64",
                     "ssim_parameters": SSIM_ARGS, "regions": REGIONS,
                     "roi_rule": "all GT person boxes, floor/ceil clipped to 640, min dimension >=11; within-image average then image average",
                     "lpips": {"package": "lpips==0.1.4", "net": "alex", "version": "0.1", "spatial": False,
                               "input": "RGB [0,1] mapped and clamped to [-1,1]", "roi_resize": "224x224 bicubic align_corners=False",
                               "backbone_sha256": sha(backbone), "learned_sha256": sha(learned), "device": str(device),
                               "cuda_matmul_allow_tf32": False, "cudnn_allow_tf32": True},
                     "aggregation": "288 images equally weighted; overall six fixed training sources equally weighted",
                     "cpu_renderer_threads": 2,
                     "code_sha256": {"run_metrics.py": sha(__file__), "pixel_metrics.py": sha(OUT / "pixel_metrics.py")},
                     "versions": {"numpy": np.__version__, "torch": torch.__version__, "scipy": scipy.__version__,
                                  "skimage": skimage.__version__, "pillow": PIL.__version__}}
    protocol_hash = hashlib.sha256(json.dumps(config_record, sort_keys=True).encode()).hexdigest()
    write_json(OUT / "protocol.json", config_record)
    _, dataset = create_dataloader(check_dataset(config["data_yaml"])["val"], 640, 1, 32,
                                   workers=0, shuffle=False, preprocess="advpatch")
    lookup = {path: i for i, path in enumerate(dataset.im_files)}
    assert set(lookup) == {p["image"] for p in population}

    def load_image(sample):
        image, targets, path, shapes = dataset[lookup[sample["image"]]]
        assert path == sample["image"] and len(targets) == sample["targets"] and (targets[:, 1] == 0).all()
        clean = image.float().div(255).unsqueeze(0)
        reference = clean[0].permute(1, 2, 0).contiguous().numpy()
        coverage = apply_patch(torch.zeros_like(clean), targets, torch.ones(3, 300, 300), 0.25).bool()
        boxes = []
        for row in targets:
            xc, yc, width, height = (row[2:6] * 640).tolist()
            boxes.append([max(0, math.floor(xc-width/2)), max(0, math.floor(yc-height/2)),
                          min(640, math.ceil(xc+width/2)), min(640, math.ceil(yc+height/2))])
        valid = [j for j, (x0, y0, x1, y1) in enumerate(boxes) if min(x1-x0, y1-y0) >= 11]
        assert valid, path
        with Image.open(path) as im:
            width, height = im.size
        side = max(width, height)
        left, top = (side-width)//2, (side-height)//2
        content_box = [math.ceil(left*640/side), math.ceil(top*640/side),
                       math.floor((left+width)*640/side), math.floor((top+height)*640/side)]
        return clean, reference, targets, coverage, boxes, valid, content_box

    def render(clean, targets, coverage, source):
        candidates = []
        for key in METHODS:
            attacked = apply_patch(clean, targets, patches[source][key], 0.25)
            assert torch.equal(attacked[~coverage], clean[~coverage])
            candidates.append(attacked[0].permute(1, 2, 0).contiguous().numpy())
        return candidates

    def tensor(array):
        return torch.from_numpy(np.ascontiguousarray(array)).permute(2, 0, 1).unsqueeze(0).float()

    def score_pair(reference, candidates):
        ref = reference.mul(2).sub(1).clamp(-1, 1).to(device)
        cand = candidates.mul(2).sub(1).clamp(-1, 1).to(device)
        return model(ref, cand).reshape(-1).cpu().numpy().astype(np.float64)

    def perceptual(reference, candidates, content_box, boxes, valid):
        from pixel_metrics import crop
        image_scores, person_scores = {}, {}
        for region, box in [("full_canvas_640", None), ("content_rect", content_box)]:
            ref = tensor(reference if box is None else crop(reference, box))
            cand = torch.cat([tensor(c if box is None else crop(c, box)) for c in candidates])
            values = score_pair(ref.expand(len(METHODS), -1, -1, -1), cand)
            for key, value in zip(METHODS, values):
                image_scores[(key, region)] = float(value)
        refs = torch.cat([F.interpolate(tensor(crop(reference, boxes[j])), size=(224, 224), mode="bicubic", align_corners=False)
                          for j in valid])
        for key, candidate in zip(METHODS, candidates):
            rois = torch.cat([F.interpolate(tensor(crop(candidate, boxes[j])), size=(224, 224), mode="bicubic", align_corners=False)
                              for j in valid])
            values = np.concatenate([score_pair(refs[k:k+32], rois[k:k+32]) for k in range(0, len(valid), 32)])
            image_scores[(key, "person_roi_per_image")] = float(values.mean())
            for j, value in zip(valid, values):
                person_scores[(key, j)] = float(value)
        return image_scores, person_scores

    zeros = np.zeros((32, 32, 3), dtype=np.float64)
    assert abs(measure(zeros, zeros + 0.1)["psnr_db"] - 20) < 1e-10
    assert measure(zeros, zeros)["ssim"] == 1.0

    with torch.inference_mode():
        assert abs(float(score_pair(torch.zeros(1, 3, 224, 224), torch.zeros(1, 3, 224, 224))[0])) < 1e-8
        if args.smoke:
            old = read(PILOT / "manifest.json")
            pixel_expected = list(csv.DictReader((PILOT / "per_image.csv").open()))
            lp_expected = list(csv.DictReader((PILOT / "lpips_per_image.csv").open()))
            errors = {"psnr_db": [], "ssim": [], "lpips": []}
            for sample in old["samples"]:
                clean, ref, targets, coverage, boxes, valid, content_box = load_image(sample)
                cand = render(clean, targets, coverage, "yolov5s")
                saved = np.load(PILOT / "tensors" / (sample["id"] + ".npz"))
                assert np.array_equal(ref, saved["clean"])
                assert boxes == sample["person_rois"] and valid == sample["valid_roi_ids"]
                for key, image in zip(METHODS[:3], cand[:3]):
                    assert np.array_equal(image, saved[key]), key
                img_rows, person_rows = measure_image((ref, cand, METHODS, content_box, boxes, valid))
                lp_image, _ = perceptual(ref, cand, content_box, boxes, valid)
                for row in img_rows:
                    if row["method"] == "pnap":
                        continue
                    e = next(r for r in pixel_expected if r["sample_id"] == sample["id"] and r["method"] == row["method"] and r["region"] == row["region"])
                    for field in ["psnr_db", "ssim"]:
                        errors[field].append(abs(row[field] - float(e[field])))
                    if row["region"] != "content_rect":
                        e = next(r for r in lp_expected if r["sample_id"] == sample["id"] and r["method"] == row["method"] and r["region"] == row["region"])
                        errors["lpips"].append(abs(lp_image[(row["method"], row["region"])] - float(e["lpips"])))
                emit("Smoke validated " + sample["id"])
            maxima = {field: max(values) for field, values in errors.items()}
            assert maxima["psnr_db"] < 1e-10 and maxima["ssim"] < 1e-12 and maxima["lpips"] < 1e-5, maxima
            write_json(OUT / "smoke_validation.json", {"passed": True, "images": 5, "rendered_arrays_exact": True,
                                                       "scores_checked": {k: len(v) for k, v in errors.items()}, "max_absolute_error": maxima,
                                                       "patches_verified": 24, "image_label_pairs_verified": 288,
                                                       "recolor_max_abs_error": recolor_errors})
            emit("Smoke passed " + json.dumps(maxima))
            return

        assert read(OUT / "smoke_validation.json")["passed"]
        started = time.monotonic()
        all_images, all_persons, geometry = [], [], []
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            for source_index, source in enumerate(ORDER):
                checkpoint = OUT / "per_source" / (source + "_complete.json")
                image_file = OUT / "per_source" / (source + "_per_image.csv")
                person_file = OUT / "per_source" / (source + "_per_person.csv")
                if checkpoint.exists():
                    record = read(checkpoint)
                    assert record["protocol_hash"] == protocol_hash
                    assert sha(image_file) == record["image_csv_sha256"] and sha(person_file) == record["person_csv_sha256"]
                    with image_file.open() as stream:
                        loaded = list(csv.DictReader(stream))
                    for r in loaded:
                        for f in FIELDS + ["mse"]:
                            r[f] = float(r[f])
                        r["roi_count"] = int(r["roi_count"])
                    all_images.extend(loaded)
                    with person_file.open() as stream:
                        all_persons.extend(csv.DictReader(stream))
                    emit("Resumed completed source " + source)
                    continue
                pending, image_rows, person_rows = deque(), [], []

                def collect():
                    future, common, lp_img, lp_person, hashes = pending.popleft()
                    images, persons = future.result()
                    for row in images:
                        key = row["method"]
                        image_rows.append({**common, **row, "lpips": lp_img[(key, row["region"])],
                                           "patch_sha256": artifacts[source][key]["sha256"], "attacked_tensor_sha256": hashes[key]})
                    for row in persons:
                        key = row["method"]
                        row["roi_xyxy"] = json.dumps(row["roi_xyxy"])
                        person_rows.append({**common, **row, "lpips": lp_person[(key, row["person_index"])],
                                            "patch_sha256": artifacts[source][key]["sha256"]})

                for i, sample in enumerate(population):
                    clean, ref, targets, coverage, boxes, valid, content_box = load_image(sample)
                    candidates = render(clean, targets, coverage, source)
                    lp_img, lp_person = perceptual(ref, candidates, content_box, boxes, valid)
                    common = {"source": source, "image_id": f"i{i:03d}", "image": Path(sample["image"]).name,
                              "clean_tensor_sha256": hashlib.sha256(ref.tobytes()).hexdigest()}
                    hashes = {key: hashlib.sha256(array.tobytes()).hexdigest() for key, array in zip(METHODS, candidates)}
                    future = pool.submit(measure_image, (ref, candidates, METHODS, content_box, boxes, valid))
                    pending.append((future, common, lp_img, lp_person, hashes))
                    if source_index == 0:
                        geometry.append({**sample, "image_id": common["image_id"], "person_rois": boxes,
                                         "valid_roi_ids": valid, "content_xyxy": content_box,
                                         "patch_pixels": int(coverage[0, 0].sum()), "clean_tensor_sha256": common["clean_tensor_sha256"]})
                    if len(pending) >= args.workers * 2:
                        collect()
                    if (i + 1) % 12 == 0:
                        emit(f"{source} {i+1}/288, elapsed={time.monotonic()-started:.1f}s")
                        write_json(OUT / "status.json", {"status": "running", "source": source,
                                                        "source_index": source_index, "images_submitted": i+1,
                                                        "sources_total": 6, "elapsed_seconds": time.monotonic()-started})
                while pending:
                    collect()
                assert len(image_rows) == 288 * 4 * 3
                write_csv(image_file, image_rows)
                write_csv(person_file, person_rows)
                if source_index == 0:
                    write_json(OUT / "sample_manifest.json", geometry)
                write_json(checkpoint, {"protocol_hash": protocol_hash, "image_csv_sha256": sha(image_file),
                                        "person_csv_sha256": sha(person_file), "images": 288})
                all_images.extend(image_rows)
                all_persons.extend(person_rows)
                emit("Completed source " + source)

        assert len(all_images) == 6 * 288 * 4 * 3
        write_csv(OUT / "per_image.csv", all_images)
        write_csv(OUT / "per_person.csv", all_persons)
        geometry = read(OUT / "sample_manifest.json")

        summary, overall = [], []
        def statistics(rows, prefix):
            result = dict(prefix)
            result["images"] = len(rows)
            for field in FIELDS:
                values = np.array([r[field] for r in rows], dtype=np.float64)
                assert np.isfinite(values).all(), (prefix, field)
                result[field + "_mean"] = float(values.mean())
                result[field + "_sd"] = float(values.std(ddof=1))
            return result
        for source in ORDER:
            for key in METHODS:
                for region in REGIONS:
                    selected = [r for r in all_images if r["source"] == source and r["method"] == key and r["region"] == region]
                    assert len(selected) == 288
                    summary.append(statistics(selected, {"source": source, "method": key, "label": LABELS[key], "region": region}))
        for key in METHODS:
            for region in REGIONS:
                selected = [r for r in all_images if r["method"] == key and r["region"] == region]
                groups = {f"i{i:03d}": [] for i in range(288)}
                for row in selected:
                    groups[row["image_id"]].append(row)
                assert all(len(group) == 6 for group in groups.values())
                image_means = [{field: float(np.mean([r[field] for r in group])) for field in FIELDS}
                               for group in groups.values()]
                overall.append(statistics(image_means, {"method": key, "label": LABELS[key], "region": region, "sources": 6}))
        write_csv(OUT / "summary.csv", summary)
        write_csv(OUT / "overall_summary.csv", overall)
        write_json(OUT / "validation.json", {"passed": True, "sources": 6, "methods": 4, "patches": 24,
                                              "image_method_pairs": 6912, "per_image_rows": len(all_images),
                                              "per_person_rows": len(all_persons), "eligible_rois_per_image": [len(g["valid_roi_ids"]) for g in geometry],
                                              "all_image_label_hashes_verified": True, "outside_patch_unchanged": True,
                                              "patch_recolor_max_abs_error": recolor_errors,
                                              "smoke_validation": read(OUT / "smoke_validation.json"), "elapsed_seconds": time.monotonic()-started})
        write_json(OUT / "status.json", {"status": "complete", "sources": 6, "image_method_pairs": 6912,
                                        "elapsed_seconds": time.monotonic()-started})
        emit("COMPLETE " + json.dumps(overall, ensure_ascii=False))


if __name__ == "__main__":
    main()
