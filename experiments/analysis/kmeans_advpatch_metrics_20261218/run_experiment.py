"""Evaluate per-person K-means recoloring of frozen AdvPatch donors on INRIA."""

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
CODE = ROOT / "experiments/ours/yolov5-advreal-recolor-20260910"
PREVIOUS = ROOT / "experiments/analysis/p_series_advpatch_pnap_metrics_20261111"
PIXEL_METRICS = ROOT / "experiments/analysis/article_png_metrics_20261216"
PALETTES = ROOT / "experiments/analysis/kmeans_base_colors_20261218/outputs/inria_val"
PILOT = ROOT / "experiments/analysis/psnr_ssim_five_20261018"
ORDER = ["yolov2", "yolov3", "yolov4", "yolov5s", "yolov5m", "fasterrcnn"]
METHODS = ["advpatch", "kmeans"]
REGIONS = ["content_rect", "person_roi_per_image"]

for key, leaf in {"TMPDIR": "tmp", "XDG_CACHE_HOME": "cache", "XDG_CONFIG_HOME": "config",
                  "MPLCONFIGDIR": "mplconfig", "YOLOV5_CONFIG_DIR": "yolo_config", "YOLO_CONFIG_DIR": "yolo_config",
                  "TORCH_HOME": "torch", "NUMBA_CACHE_DIR": "numba"}.items():
    os.environ[key] = str(OUT / "runtime" / leaf)
os.environ.update(PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  OPENBLAS_NUM_THREADS="1", MPLBACKEND="Agg", YOLOv5_AUTOINSTALL="false", GIT_OPTIONAL_LOCKS="0")
sys.dont_write_bytecode = True
sys.path.insert(0, str(OUT / ".deps"))
sys.path.insert(0, str(PIXEL_METRICS))
from pixel_metrics import SSIM_ARGS, crop, measure_image


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def write_csv(path, rows):
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detector", choices=ORDER, required=True)
    parser.add_argument("--device", default="cuda:6")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    result = OUT / ("smoke" if args.smoke else "per_source") / args.detector
    result.mkdir(parents=True, exist_ok=True)
    if (result / "complete.json").exists():
        raise SystemExit(f"Completed output already exists: {result}")

    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    sys.path.insert(0, str(PILOT / ".deps"))
    import lpips
    sys.path.insert(0, str(CODE))
    from detector_backends import DetectorBackend
    from utils.dataloaders import create_dataloader
    from utils.general import check_dataset, scale_boxes, xywh2xyxy
    from utils.metrics import ap_per_class, process_batch
    from utils.patch import apply_patch, load_patch, recolor

    torch.set_num_threads(2)
    torch.manual_seed(0)
    np.random.seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    config = read(ROOT / "experiments/baselines/tsea_nap_20260912/manifest.json")
    donor = read(PREVIOUS / "protocol.json")["artifacts"][args.detector]["advpatch"]
    assert sha(ROOT / donor["path"]) == donor["sha256"]
    patch = load_patch(ROOT / donor["path"], device="cpu")
    assert patch.shape == (3, 300, 300) and patch.isfinite().all()
    _, dataset = create_dataloader(check_dataset(config["data_yaml"])["val"], 640, 1, 32,
                                   workers=0, shuffle=False, rect=False, preprocess="advpatch")
    assert len(dataset) == 288
    old_geometry = {Path(p["image"]).name: p for p in read(PREVIOUS / "sample_manifest.json")}
    palette_manifest = read(PALETTES / "manifest.json")
    assert palette_manifest["image_count"] == 288 and palette_manifest["palette_count"] == 589
    palette_lookup = {entry["image"]: PALETTES / entry["result"] for entry in palette_manifest["images"]}
    assert set(palette_lookup) == {Path(path).name for path in dataset.im_files}
    perceptual = lpips.LPIPS(net="alex", version="0.1", spatial=False,
                            model_path=str(PILOT / ".deps/lpips/weights/v0.1/alex.pth"),
                            verbose=False).to(device).eval()
    detector = DetectorBackend(args.detector, device=device, image_size=640, fused=True,
                               conf_threshold=config["conf_thres"], nms_iou=config["nms_iou"],
                               max_det=config["max_det"], cache_dir=OUT / "runtime/detector_hub")
    assert sha(detector.weight_path) == config["detectors"][args.detector]["sha256"]
    protocol = {"date": "2026-12-18", "detector": args.detector, "donor": donor,
                "palette_manifest_sha256": sha(PALETTES / "manifest.json"),
                "mapping": "clamp(source_RGB_in_0..1 @ (base_colors_RGB / 255), 0, 1); no weight normalization",
                "palette_assignment": "each target uses its own frozen background-ring palette; match native xyxy to cached labels",
                "color_order": "frozen descending background occupancy; rows correspond to donor R,G,B weights",
                "preprocess": config["pixel_pipeline"], "imgsz": 640, "patch_area_fraction": 0.25,
                "test_eot": False, "placement": "existing apply_patch; target iteration order preserved",
                "metrics": "YOLOv5 ap_per_class/process_batch; person class; AP50 and AP50:95",
                "conf_thres": config["conf_thres"], "nms_iou": config["nms_iou"], "max_det": config["max_det"],
                "reference": "same clean rendered image", "regions": REGIONS, "ssim": SSIM_ARGS,
                "roi": "all GT persons, floor/ceil clipped to 640; per-image mean then mean over 288 images",
                "lpips": "official AlexNet v0.1; RGB mapped to [-1,1]; ROI bicubic 224x224 align_corners=False",
                "lpips_backbone_sha256": sha(OUT / "runtime/torch/hub/checkpoints/alexnet-owt-7be5be79.pth"),
                "lpips_learned_sha256": sha(PILOT / ".deps/lpips/weights/v0.1/alex.pth"),
                "weights_sha256": sha(detector.weight_path), "script_sha256": sha(__file__),
                "renderer_sha256": sha(CODE / "utils/patch.py"), "pixel_metrics_sha256": sha(PIXEL_METRICS / "pixel_metrics.py"),
                "device": str(device), "batch_size": args.batch_size, "numpy": np.__version__, "torch": torch.__version__}
    write_json(result / "protocol.json", protocol)
    stats = {method: [] for method in ["clean"] + METHODS}
    detection_rows, image_rows, person_rows, patch_rows = [], [], [], []
    pending, buffer = deque(), []
    iouv = torch.linspace(0.5, 0.95, 10, device=device)

    def tensor(array):
        return torch.from_numpy(np.ascontiguousarray(array)).permute(2, 0, 1).unsqueeze(0).float()

    def lp_score(refs, candidates):
        refs = refs.mul(2).sub(1).clamp(-1, 1).to(device)
        candidates = candidates.mul(2).sub(1).clamp(-1, 1).to(device)
        return perceptual(refs, candidates).reshape(-1).cpu().numpy().astype(np.float64)

    def score_lpips(reference, candidates, content_box, boxes):
        image_scores, person_scores = {}, {}
        refs = tensor(crop(reference, content_box)).expand(len(METHODS), -1, -1, -1)
        content = torch.cat([tensor(crop(candidate, content_box)) for candidate in candidates])
        for method, value in zip(METHODS, lp_score(refs, content)):
            image_scores[(method, "content_rect")] = float(value)
        rois = torch.cat([F.interpolate(tensor(crop(reference, box)), (224, 224), mode="bicubic", align_corners=False) for box in boxes])
        for method, candidate in zip(METHODS, candidates):
            attacked = torch.cat([F.interpolate(tensor(crop(candidate, box)), (224, 224), mode="bicubic", align_corners=False) for box in boxes])
            values = np.concatenate([lp_score(rois[i:i+16], attacked[i:i+16]) for i in range(0, len(boxes), 16)])
            image_scores[(method, "person_roi_per_image")] = float(values.mean())
            for i, value in enumerate(values):
                person_scores[(method, i)] = float(value)
        return image_scores, person_scores

    def collect():
        future, common, lp_image, lp_person = pending.popleft()
        images, persons = future.result()
        for row in images:
            image_rows.append({**common, **row, "lpips": lp_image[(row["method"], row["region"])]})
        for row in persons:
            row["roi_xyxy"] = json.dumps(row["roi_xyxy"])
            person_rows.append({**common, **row, "lpips": lp_person[(row["method"], row["person_index"])]})

    def detect_batch():
        for method in ["clean"] + METHODS:
            images = torch.cat([entry[method] for entry in buffer]).to(device)
            for entry, predictions in zip(buffer, detector.predict(images)):
                labels = entry["targets"][:, 1:].to(device).clone()
                labels[:, 1:] *= 640
                native = predictions.clone()
                scale_boxes((640, 640), native[:, :4], entry["shapes"][0], entry["shapes"][1])
                boxes = xywh2xyxy(labels[:, 1:5])
                scale_boxes((640, 640), boxes, entry["shapes"][0], entry["shapes"][1])
                labels_native = torch.cat((labels[:, :1], boxes), 1)
                correct = process_batch(native, labels_native, iouv) if len(predictions) else torch.zeros((0, 10), dtype=torch.bool, device=device)
                stats[method].append((correct.cpu(), predictions[:, 4].cpu(), predictions[:, 5].cpu(), labels[:, 0].cpu()))
                detection_rows.append({"source": args.detector, "image": entry["name"], "method": method,
                                       "gt_persons": len(labels), "predictions": len(predictions),
                                       "tp50": int(correct[:, 0].sum()), "person_predictions": int((predictions[:, 5] == 0).sum())})
        buffer.clear()

    started = time.monotonic()
    count = 3 if args.smoke else 288
    with torch.inference_mode(), ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        detector.predict(torch.zeros(1, 3, 640, 640, device=device))
        assert abs(float(lp_score(torch.zeros(1, 3, 224, 224), torch.zeros(1, 3, 224, 224))[0])) < 1e-8
        for index in range(count):
            image, targets, path, shapes = dataset[index]
            name = Path(path).name
            clean = image.float().div(255).unsqueeze(0)
            reference = clean[0].permute(1, 2, 0).contiguous().numpy()
            assert hashlib.sha256(reference.tobytes()).hexdigest() == old_geometry[name]["clean_tensor_sha256"]
            palette_file = palette_lookup[name]
            data = read(palette_file)
            assert sha(path) == data["image_sha256"] and sha(dataset.label_files[index]) == data["labels_sha256"]
            assert len(targets) == len(data["palettes"]) and (targets[:, 1] == 0).all()
            native_labels = dataset.labels[index]
            width, height = data["image_size_wh"]
            matched = set()
            environment = clean.clone()
            native_patches = []
            for target_index, (row, label) in enumerate(zip(targets, native_labels)):
                _, cx, cy, bw, bh = label.astype(np.float64)
                box = np.array([(cx-bw/2)*width, (cy-bh/2)*height, (cx+bw/2)*width, (cy+bh/2)*height])
                errors = [np.max(np.abs(box-np.array(p["target_box_xyxy"]))) for p in data["palettes"]]
                palette_index = int(np.argmin(errors))
                assert errors[palette_index] < 0.002 and palette_index not in matched, (name, errors)
                matched.add(palette_index)
                palette = data["palettes"][palette_index]
                colors = np.asarray(palette["base_colors_rgb"], dtype=np.float32)
                raw = patch.permute(1, 2, 0) @ torch.from_numpy(colors / 255)
                transformed = recolor(patch, colors)
                torch.testing.assert_close(transformed, raw.clamp(0, 1).permute(2, 0, 1), atol=0, rtol=0)
                environment = apply_patch(environment, row.unsqueeze(0), transformed, 0.25)
                native_patches.append(transformed)
                patch_rows.append({"source": args.detector, "image": name, "person_index": target_index,
                                   "palette_target_index": palette["target_index"], "palette_file_sha256": sha(palette_file),
                                   "base_colors_rgb": json.dumps(colors.tolist()), "donor_sha256": donor["sha256"],
                                   "patch_tensor_sha256": hashlib.sha256(transformed.contiguous().numpy().tobytes()).hexdigest(),
                                   "clipped_components": int((raw > 1).sum()), "components": raw.numel(),
                                   "clipping_fraction": float((raw > 1).float().mean()),
                                   "white_pixels_fraction": float((transformed >= 1).all(dim=0).float().mean())})
            original = apply_patch(clean, targets, patch, 0.25)
            coverage = apply_patch(torch.zeros_like(clean), targets, torch.ones_like(patch), 0.25).bool()
            for candidate in (original, environment):
                assert torch.equal(candidate[~coverage], clean[~coverage]) and candidate.isfinite().all()
            boxes = []
            for row in targets:
                cx, cy, bw, bh = (row[2:] * 640).tolist()
                boxes.append([max(0, math.floor(cx-bw/2)), max(0, math.floor(cy-bh/2)),
                              min(640, math.ceil(cx+bw/2)), min(640, math.ceil(cy+bh/2))])
            assert boxes == old_geometry[name]["person_rois"] and all(min(b[2]-b[0], b[3]-b[1]) >= 11 for b in boxes)
            content_box = old_geometry[name]["content_xyxy"]
            candidates = [t[0].permute(1, 2, 0).contiguous().numpy() for t in (original, environment)]
            lp_image, lp_person = score_lpips(reference, candidates, content_box, boxes)
            common = {"source": args.detector, "image": name, "image_id": f"i{index:03d}",
                      "clean_tensor_sha256": hashlib.sha256(reference.tobytes()).hexdigest()}
            future = pool.submit(measure_image, (reference, candidates, METHODS, content_box, boxes, list(range(len(boxes)))))
            pending.append((future, common, lp_image, lp_person))
            if len(pending) >= args.workers * 2:
                collect()
            buffer.append({"name": name, "targets": targets, "shapes": shapes, "clean": clean, "advpatch": original, "kmeans": environment})
            if len(buffer) >= args.batch_size:
                detect_batch()
            if name == "person_and_bike_095.png" or index == 0:
                folder = result / "example_images" / Path(name).stem
                folder.mkdir(parents=True, exist_ok=True)
                for method, array in [("clean", reference)] + list(zip(METHODS, candidates)):
                    shown = np.rint(array * 255).clip(0, 255).astype(np.uint8)
                    Image.fromarray(shown).save(folder / f"{method}.png")
                    Image.fromarray(crop(shown, content_box)).save(folder / f"{method}_content.png")
                    for person_index, box in enumerate(boxes):
                        Image.fromarray(crop(shown, box)).save(folder / f"{method}_roi{person_index:02d}.png")
                np.savez_compressed(folder / "exact_metric_inputs.npz", clean=reference, **dict(zip(METHODS, candidates)))
                for person_index, transformed in enumerate(native_patches):
                    torch.save({"patch": transformed, "patch_size": 300}, folder / f"kmeans_patch{person_index:02d}.pt")
                    Image.fromarray(np.rint(transformed.permute(1, 2, 0).numpy() * 255).astype(np.uint8)).save(folder / f"kmeans_patch{person_index:02d}.png")
            if (index+1) % 12 == 0 or index+1 == count:
                status = {"source": args.detector, "images": index+1, "total": count, "seconds": time.monotonic()-started}
                print(json.dumps(status), flush=True)
                write_json(result / "status.json", status)
        if buffer:
            detect_batch()
        while pending:
            collect()

    map_rows = []
    for method, values in stats.items():
        combined = [torch.cat(items).numpy() for items in zip(*values)]
        ap50 = ap5095 = precision = recall = 0.0
        if combined[0].any():
            _, _, p, r, _, ap, classes = ap_per_class(*combined, plot=False, names={0: "person"})
            assert classes.tolist() == [0]
            ap50, ap5095, precision, recall = float(ap[:, 0].mean()), float(ap.mean()), float(p.mean()), float(r.mean())
        map_rows.append({"source": args.detector, "method": method, "images": count,
                         "map50_pct": ap50*100, "map50_95_pct": ap5095*100, "precision": precision, "recall": recall})
    summaries = []
    for method in METHODS:
        for region in REGIONS:
            selected = [row for row in image_rows if row["method"] == method and row["region"] == region]
            assert len(selected) == count
            row = {"source": args.detector, "method": method, "region": region, "images": count}
            for field in ["psnr_db", "ssim", "lpips"]:
                values = np.array([r[field] for r in selected], dtype=np.float64)
                assert np.isfinite(values).all()
                row[field + "_mean"], row[field + "_sd"] = float(values.mean()), float(values.std(ddof=1))
            summaries.append(row)
    if not args.smoke:
        assert len(patch_rows) == 589 and len(image_rows) == 288*2*2 and len(person_rows) == 589*2
    for name, rows in [("map.csv", map_rows), ("summary.csv", summaries), ("per_image.csv", image_rows),
                       ("per_person.csv", person_rows), ("recolored_patches.csv", patch_rows), ("detections.csv", detection_rows)]:
        write_csv(result / name, rows)
    write_json(result / "complete.json", {"passed": True, "images": count, "targets": len(patch_rows),
                                          "seconds": time.monotonic()-started, "protocol_sha256": sha(result / "protocol.json"),
                                          "map": map_rows, "metrics": summaries,
                                          "clipping_fraction": sum(r["clipped_components"] for r in patch_rows) / sum(r["components"] for r in patch_rows),
                                          "outside_patch_unchanged": True, "all_input_hashes_verified": True,
                                          "all_clean_tensors_match_previous": True, "all_target_palettes_matched": True})
    print("COMPLETE " + json.dumps(map_rows), flush=True)


if __name__ == "__main__":
    main()
