#!/usr/bin/env python3
"""Validate YOLOv2 attack effectiveness using the same PNG as appearance metrics."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

TASK = Path(__file__).resolve().parent
ROOT = TASK.parents[2]
CODE = ROOT / "experiments/baselines/yolov5-tsea-nap-20260912"
BASE = ROOT / "experiments/baselines/tsea_nap_20260912"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:2")
    parser.add_argument("--detector", choices=["yolov2", "yolov3", "yolov4", "yolov5s", "yolov5m", "fasterrcnn"], required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--run", type=Path, default=TASK / "runs/yolov2_seed0")
    parser.add_argument("--output", type=Path, default=TASK / "attack/yolov2_seed0")
    args = parser.parse_args()
    run, out = args.run.resolve(), args.output.resolve()
    assert run.is_relative_to(ROOT) and out.is_relative_to(ROOT)
    provenance = json.loads((run / "provenance.json").read_text())
    patch_png = run / "best.png"
    assert provenance["kind"] == "paper_implementation" and provenance["source"] == args.detector
    assert sha(patch_png) == provenance["patch_sha256"]
    assert not out.exists() or not any(out.iterdir()), "Preserve existing results"
    out.mkdir(parents=True, exist_ok=True)
    for key, leaf in {"XDG_CACHE_HOME": "cache", "XDG_CONFIG_HOME": "config", "MPLCONFIGDIR": "mpl",
                      "TORCH_HOME": "torch", "YOLOV5_CONFIG_DIR": "yolo", "YOLO_CONFIG_DIR": "yolo",
                      "CUDA_CACHE_PATH": "cuda"}.items():
        directory = out / "runtime" / leaf
        directory.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(directory)
    temporary = ROOT / ".tmp/dap_attack"
    temporary.mkdir(parents=True, exist_ok=True)
    os.environ.update(TMPDIR=str(temporary), PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1",
                      MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MPLBACKEND="Agg",
                      YOLOv5_AUTOINSTALL="false", GIT_OPTIONAL_LOCKS="0")
    import tempfile
    tempfile.tempdir = str(temporary)
    (out / "runtime/yolo/Arial.ttf").symlink_to(ROOT / "experiments/analysis/psnr_ssim_five_20261018/runtime/yolo_config/Arial.ttf")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(CODE))
    import numpy as np
    from PIL import Image
    import torch
    from detector_backends import DetectorBackend
    from eval_transfer import evaluate, write_json
    from utils.dataloaders import create_dataloader
    from utils.general import check_dataset
    torch.set_num_threads(2)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.manual_seed(0)
    np.random.seed(0)
    with Image.open(patch_png) as image:
        assert image.mode == "RGB" and image.width == image.height
        pixels = np.asarray(image, dtype=np.uint8).copy()
    texture = torch.from_numpy(pixels).permute(2, 0, 1).float().div(255)
    patch_pt = out / "evaluated_png.pt"
    torch.save({"patch": texture, "patch_size": texture.shape[-1]}, patch_pt)
    with Image.open(run / "natural_reference.png") as image:
        natural_rgb = torch.from_numpy(np.asarray(image, dtype=np.uint8).copy()).permute(2, 0, 1).float().div(255)
    natural_pt = out / "natural_reference.pt"
    torch.save({"patch": natural_rgb, "patch_size": natural_rgb.shape[-1]}, natural_pt)
    config = json.loads((BASE / "manifest.json").read_text())
    config["patch_size"] = texture.shape[-1]
    items = [{"id": "clean", "label": "Clean", "optimization_source": None},
             {"id": "natural_reference", "label": "Unoptimized natural reference", "optimization_source": None, "path": str(natural_pt), "sha256": sha(natural_pt)},
             {"id": "dap", "label": "DAP paper implementation", "optimization_source": args.detector,
              "path": str(patch_pt), "sha256": sha(patch_pt)}]
    config.update(kind="paper_implementation", provenance=provenance, patches=items, original_png_sha256=sha(patch_png),
                  reference="real INRIA GT; author paper uses clean-detector pseudo-GT")
    write_json(out / "manifest.json", config)
    model = DetectorBackend(args.detector, device=device, image_size=config["imgsz"], fused=True,
                            conf_threshold=config["conf_thres"], nms_iou=config["nms_iou"], max_det=config["max_det"], cache_dir=out / "runtime/detector_hub")
    weight_hash = sha(model.weight_path)
    assert weight_hash == config["detectors"][args.detector]["sha256"]
    loader, _ = create_dataloader(check_dataset(config["data_yaml"])["val"], config["imgsz"], args.batch_size, 32,
                                 workers=0, rect=False, pad=0, shuffle=False, preprocess=config["preprocess"])
    clean, natural, attacked = [evaluate(model, loader, item, config, out / item["id"], weight_hash) for item in items]
    write_json(out / "summary.json", {"kind": "paper_implementation", "source": args.detector, "clean": clean,
                "natural_reference": natural, "dap": attacked, "original_png_sha256": sha(patch_png),
                "ap50_drop_percentage_points": clean["map50_pct"]-attacked["map50_pct"],
                "appearance_and_attack_use_same_png_pixels": True})


if __name__ == "__main__":
    main()
