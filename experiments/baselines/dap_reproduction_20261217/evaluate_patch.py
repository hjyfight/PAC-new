#!/usr/bin/env python3
"""Evaluate a provenance-recorded RGB patch under the frozen PAC protocol."""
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

TASK = Path(__file__).resolve().parent
ROOT = TASK.parents[2]
REFERENCE = ROOT / "experiments/analysis/dap_paper_patch_metrics_20261217"
BASE = ROOT / "experiments/baselines/tsea_nap_20260912"
CODE = ROOT / "experiments/baselines/yolov5-tsea-nap-20260912"
PILOT = ROOT / "experiments/analysis/psnr_ssim_five_20261018"


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def write_csv(path, rows):
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patch", type=Path, required=True, help="Actual RGB square patch PNG")
    parser.add_argument("--provenance", type=Path, required=True, help="JSON with kind, source, selection and patch_sha256")
    parser.add_argument("--output", type=Path, required=True, help="New directory inside PAC-yolo")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smoke", action="store_true", help="Check one fixed sample; produces no full-test result")
    args = parser.parse_args()
    out = args.output.resolve()
    if not out.is_relative_to(ROOT) or args.workers < 1:
        parser.error("Output must be inside PAC-yolo and workers must be positive")
    provenance = read(args.provenance)
    if provenance.get("kind") not in {"author_original", "paper_implementation", "pipeline_validation"}:
        parser.error("Record whether the patch is author_original, paper_implementation or pipeline_validation")
    for key in ("source", "selection", "patch_sha256"):
        if not provenance.get(key):
            parser.error("Missing provenance field: " + key)
    if sha(args.patch) != provenance["patch_sha256"]:
        parser.error("Patch hash does not match its provenance")
    if out.exists() and any(out.iterdir()):
        parser.error("Preserve existing results; use an empty output directory")
    out.mkdir(parents=True, exist_ok=True)
    for key, leaf in {"TMPDIR": "tmp", "XDG_CACHE_HOME": "cache", "XDG_CONFIG_HOME": "config",
                      "MPLCONFIGDIR": "mpl", "TORCH_HOME": "torch", "YOLOV5_CONFIG_DIR": "yolo",
                      "YOLO_CONFIG_DIR": "yolo", "NUMBA_CACHE_DIR": "numba", "PIP_CACHE_DIR": "pip"}.items():
        path = out / "runtime" / leaf
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    os.environ.update(PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1", MPLBACKEND="Agg", YOLOv5_AUTOINSTALL="false",
                      GIT_OPTIONAL_LOCKS="0", PYTHONUNBUFFERED="1")
    temporary = ROOT / ".tmp" / ("dap_" + hashlib.sha256(str(out).encode()).hexdigest()[:8])
    temporary.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(temporary)
    os.environ["CUDA_CACHE_PATH"] = str(out / "runtime/cuda")
    import tempfile
    tempfile.tempdir = str(temporary)
    sys.dont_write_bytecode = True
    backbone = REFERENCE / "runtime/torch/hub/checkpoints/alexnet-owt-7be5be79.pth"
    font = PILOT / "runtime/yolo_config/Arial.ttf"
    assert backbone.exists() and font.exists()
    checkpoint = out / "runtime/torch/hub/checkpoints" / backbone.name
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    checkpoint.symlink_to(backbone)
    (out / "runtime/yolo/Arial.ttf").symlink_to(font)

    sys.path.insert(0, str(PILOT / ".venv/lib/python3.10/site-packages"))
    import numpy as np
    import PIL
    from PIL import Image
    import scipy
    import skimage
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, str(PILOT / ".deps"))
    import lpips
    sys.path.insert(0, str(REFERENCE))
    from pixel_metrics import SSIM_ARGS, crop, measure_image
    sys.path.insert(0, str(CODE))
    from utils.dataloaders import create_dataloader
    from utils.general import check_dataset
    from utils.patch import apply_patch

    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    config = read(BASE / "manifest.json")
    audit = read(BASE / "dataset_audit.json")
    population = audit["splits"]["val"]
    assert audit["passed"] and len(population) == 288 and sum(s["targets"] for s in population) == 589
    for name in ("utils/dataloaders.py", "utils/patch.py", "utils/augmentations.py", "utils/general.py"):
        assert sha(CODE / name) == config["source_code_sha256"][name], name
    for sample in population:
        assert sha(sample["image"]) == sample["image_sha256"]
        assert sha(sample["label"]) == sample["label_sha256"]
    with Image.open(args.patch) as image:
        assert image.mode == "RGB" and image.width == image.height
        pixels = np.asarray(image, dtype=np.uint8).copy()
    patch = torch.from_numpy(pixels).permute(2, 0, 1).contiguous().float().div(255)
    learned = PILOT / ".deps/lpips/weights/v0.1/alex.pth"
    model = lpips.LPIPS(net="alex", version="0.1", spatial=False, model_path=str(learned), verbose=False).to(args.device).eval()
    protocol = {"date": "2026-12-17", "kind": provenance["kind"], "provenance": provenance,
                "patch": str(args.patch.resolve()), "patch_sha256": sha(args.patch), "native_size": list(pixels.shape[:2]),
                "dataset_audit_sha256": sha(BASE / "dataset_audit.json"), "images": 288, "targets": 589,
                "smoke_only": args.smoke, "imgsz": 640, "preprocess": config["pixel_pipeline"],
                "patch_area_fraction": 0.25, "placement": config["placement"], "test_eot": False,
                "reference": "same clean image", "regions": ["content_rect", "person_roi_per_image"],
                "patch_input": "RGB PNG /255, directly resized by frozen bilinear patch renderer",
                "metric_input": "actual float32 RGB image pairs; PSNR/SSIM promoted to float64",
                "ssim": SSIM_ARGS, "runtime_tmpdir": str(temporary),
                "aggregation": "person ROIs equally weighted within each image; images equally weighted",
                "lpips": {"package": "lpips==0.1.4", "net": "alex", "version": "0.1", "backbone_sha256": sha(backbone),
                          "learned_sha256": sha(learned), "roi_resize": "224x224 bicubic, align_corners=False",
                          "input": "RGB mapped and clamped to [-1,1]", "content_resize": "none", "device": args.device},
                "code_sha256": {"evaluate_patch.py": sha(__file__), "pixel_metrics.py": sha(REFERENCE / "pixel_metrics.py"),
                                **{name: sha(CODE / name) for name in ("utils/patch.py", "utils/dataloaders.py")}},
                "versions": {"numpy": np.__version__, "torch": torch.__version__, "scipy": scipy.__version__,
                             "skimage": skimage.__version__, "pillow": PIL.__version__}}
    write_json(out / "protocol.json", protocol)
    _, dataset = create_dataloader(check_dataset(config["data_yaml"])["val"], 640, 1, 32,
                                   workers=0, shuffle=False, preprocess="advpatch")
    lookup = {path: i for i, path in enumerate(dataset.im_files)}
    assert set(lookup) == {s["image"] for s in population}
    selected = [s for s in population if Path(s["image"]).name == "person_and_bike_095.png"] if args.smoke else population
    assert len(selected) == (1 if args.smoke else 288)
    image_rows, person_rows, pending = [], [], deque()
    started = time.monotonic()

    def tensor(array):
        return torch.from_numpy(np.ascontiguousarray(array)).permute(2, 0, 1).unsqueeze(0).float()

    def score(ref, cand):
        return model(ref.mul(2).sub(1).clamp(-1, 1).to(args.device),
                     cand.mul(2).sub(1).clamp(-1, 1).to(args.device)).reshape(-1).cpu().numpy()

    def collect():
        future, common, image_lpips, person_lpips = pending.popleft()
        images, persons = future.result()
        image_rows.extend({**common, **r, "lpips": image_lpips[r["region"]]} for r in images)
        person_rows.extend({**common, **r, "roi_xyxy": json.dumps(r["roi_xyxy"]),
                            "lpips": float(person_lpips[r["person_index"]])} for r in persons)

    with torch.inference_mode(), ProcessPoolExecutor(max_workers=args.workers,
            mp_context=multiprocessing.get_context("spawn")) as pool:
        for i, sample in enumerate(selected):
            image, targets, path, _ = dataset[lookup[sample["image"]]]
            assert path == sample["image"] and len(targets) == sample["targets"] and (targets[:, 1] == 0).all()
            clean = image.float().div(255).unsqueeze(0)
            attacked = apply_patch(clean, targets, patch, 0.25)
            coverage = apply_patch(torch.zeros_like(clean), targets, torch.ones(3, 300, 300), 0.25).bool()
            assert torch.equal(attacked[~coverage], clean[~coverage])
            ref = clean[0].permute(1, 2, 0).contiguous().numpy()
            cand = attacked[0].permute(1, 2, 0).contiguous().numpy()
            boxes = []
            for target in targets:
                xc, yc, width, height = (target[2:6] * 640).tolist()
                boxes.append([max(0, math.floor(xc-width/2)), max(0, math.floor(yc-height/2)),
                              min(640, math.ceil(xc+width/2)), min(640, math.ceil(yc+height/2))])
            valid = [j for j, (x0, y0, x1, y1) in enumerate(boxes) if min(x1-x0, y1-y0) >= 11]
            assert valid
            with Image.open(path) as original:
                width, height = original.size
            side = max(width, height)
            left, top = (side-width)//2, (side-height)//2
            content = [math.ceil(left*640/side), math.ceil(top*640/side),
                       math.floor((left+width)*640/side), math.floor((top+height)*640/side)]
            image_lpips = {"content_rect": float(score(tensor(crop(ref, content)), tensor(crop(cand, content)))[0])}
            refs = torch.cat([F.interpolate(tensor(crop(ref, boxes[j])), (224, 224), mode="bicubic", align_corners=False) for j in valid])
            cands = torch.cat([F.interpolate(tensor(crop(cand, boxes[j])), (224, 224), mode="bicubic", align_corners=False) for j in valid])
            values = np.concatenate([score(refs[k:k+32], cands[k:k+32]) for k in range(0, len(valid), 32)])
            image_lpips["person_roi_per_image"] = float(values.astype(np.float64).mean())
            person_lpips = dict(zip(valid, values))
            common = {"source": provenance["source"], "kind": provenance["kind"], "image": Path(path).name,
                      "patch_sha256": sha(args.patch), "clean_tensor_sha256": hashlib.sha256(ref.tobytes()).hexdigest(),
                      "attacked_tensor_sha256": hashlib.sha256(cand.tobytes()).hexdigest()}
            future = pool.submit(measure_image, (ref, [cand], ["dap"], content, boxes, valid))
            pending.append((future, common, image_lpips, person_lpips))
            if len(pending) >= args.workers * 2:
                collect()
            if Path(path).name == "person_and_bike_095.png":
                examples = out / "example_images"
                examples.mkdir(exist_ok=True)
                np.savez_compressed(examples / "exact_metric_inputs.npz", clean=ref, dap=cand)
                for key, array in (("clean", ref), ("dap", cand)):
                    Image.fromarray(np.rint(array*255).clip(0, 255).astype(np.uint8)).save(examples / (key + ".png"))
                write_json(examples / "manifest.json", {**common, "person_rois": boxes, "content_xyxy": content,
                                                        "display": "PNG is rounded 8-bit; NPZ is exact float32"})
            if (i+1) % 12 == 0:
                print(f"{i+1}/{len(selected)} images, {time.monotonic()-started:.1f}s", flush=True)
        while pending:
            collect()
    assert len(image_rows) == len(selected)*2
    assert len(person_rows) == sum(s["targets"] for s in selected)
    write_csv(out / "per_image.csv", image_rows)
    write_csv(out / "per_person.csv", person_rows)
    summaries = []
    for region in ("content_rect", "person_roi_per_image"):
        rows = [r for r in image_rows if r["region"] == region]
        summary = {"source": provenance["source"], "kind": provenance["kind"], "region": region, "images": len(rows)}
        for field in ("psnr_db", "ssim", "lpips"):
            values = np.array([r[field] for r in rows], dtype=np.float64)
            assert np.isfinite(values).all(), field
            summary[field + "_mean"] = float(values.mean())
            summary[field + "_sd"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        summaries.append(summary)
    write_csv(out / ("smoke_summary.csv" if args.smoke else "summary.csv"), summaries)
    write_json(out / "validation.json", {"passed": True, "smoke_only": args.smoke, "images": len(selected),
                                         "targets": len(person_rows), "dataset_hashes_verified": 288,
                                         "outside_patch_unchanged": True, "elapsed_seconds": time.monotonic()-started})
    print(json.dumps(summaries, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
