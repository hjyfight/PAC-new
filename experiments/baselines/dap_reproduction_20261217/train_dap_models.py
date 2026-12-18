#!/usr/bin/env python3
"""DAP object-selection and similarity-loss interpretations, separately recorded."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

TASK = Path(__file__).resolve().parent
ROOT = TASK.parents[2]
CODE = ROOT / "experiments/baselines/yolov5-tsea-nap-20260912"
BASE = ROOT / "experiments/baselines/tsea_nap_20260912"
NATURAL = BASE / "author/Naturalistic-Adversarial-Patch/adversarialYolo/data/dog.jpg"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--detector", choices=["yolov2", "yolov3", "yolov4", "yolov5s", "yolov5m", "fasterrcnn"], required=True)
    parser.add_argument("--micro-batch-size", type=int)
    parser.add_argument("--device", default="cuda:2")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--patch-size", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--det-loss", choices=["person_max_mean"], default="person_max_mean")
    parser.add_argument("--sim-loss", choices=["cosine_squared"], default="cosine_squared")
    parser.add_argument("--smoke", action="store_true", help="Two full-gradient steps, no reproduction result")
    args = parser.parse_args()
    micro_batch = min(args.batch_size, args.micro_batch_size or args.batch_size)
    assert micro_batch > 0
    out = args.output.resolve()
    if not out.is_relative_to(ROOT) or min(args.epochs, args.batch_size, args.patch_size) < 1:
        parser.error("Output must be inside PAC-yolo and sizes/budget must be positive")
    if out.exists() and any(out.iterdir()):
        parser.error("Preserve existing runs; choose a new output directory")
    out.mkdir(parents=True, exist_ok=True)
    for key, leaf in {"TMPDIR": "tmp", "XDG_CACHE_HOME": "cache", "XDG_CONFIG_HOME": "config",
                      "MPLCONFIGDIR": "mpl", "TORCH_HOME": "torch", "YOLOV5_CONFIG_DIR": "yolo",
                      "YOLO_CONFIG_DIR": "yolo", "NUMBA_CACHE_DIR": "numba", "PIP_CACHE_DIR": "pip"}.items():
        directory = out / "runtime" / leaf
        directory.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(directory)
    os.environ.update(PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1", MPLBACKEND="Agg", YOLOv5_AUTOINSTALL="false",
                      GIT_OPTIONAL_LOCKS="0", PYTHONUNBUFFERED="1")
    # multiprocessing adds a socket filename; Linux limits its entire path to 107 bytes.
    temporary = ROOT / ".tmp" / ("dap_" + hashlib.sha256(str(out).encode()).hexdigest()[:8])
    temporary.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(temporary)
    os.environ["CUDA_CACHE_PATH"] = str(out / "runtime/cuda")
    import tempfile
    tempfile.tempdir = str(temporary)
    sys.dont_write_bytecode = True
    font = ROOT / "experiments/analysis/psnr_ssim_five_20261018/runtime/yolo_config/Arial.ttf"
    (out / "runtime/yolo/Arial.ttf").symlink_to(font)
    sys.path.insert(0, str(CODE))
    import numpy as np
    from PIL import Image
    import torch
    import torch.nn.functional as F
    from torchvision.transforms import InterpolationMode, RandomPerspective
    from torchvision.transforms import functional as TF
    from detector_backends import DetectorBackend
    from detector_candidates import PersonCandidates
    from utils.dataloaders import create_dataloader
    from utils.general import check_dataset
    from utils.patch import apply_patch

    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)
    shared = json.loads((BASE / "manifest.json").read_text())
    audit = json.loads((BASE / "dataset_audit.json").read_text())
    population = audit["splits"]["train"]
    assert audit["passed"] and len(population) == 614
    for sample in population:
        assert sha(sample["image"]) == sample["image_sha256"]
        assert sha(sample["label"]) == sample["label_sha256"]
    model = DetectorBackend(args.detector, device=device, image_size=416, fused=False, cache_dir=out / "runtime/detector_hub")
    candidates = PersonCandidates(model)
    assert sha(model.weight_path) == shared["detectors"][args.detector]["sha256"]
    assert not any(p.requires_grad for p in model.parameters())
    loader, dataset = create_dataloader(check_dataset(shared["data_yaml"])["train"], 416,
                                        micro_batch, 32, workers=args.workers,
                                        shuffle=True, seed=args.seed, preprocess="advpatch")
    assert set(dataset.im_files) == {s["image"] for s in population}
    with Image.open(NATURAL) as image:
        # Public Darknet dog photo already present in the reference source tree.
        # A deterministic center square supplies a natural target without test-image use.
        image = image.convert("RGB")
        width, height = image.size
        side = min(width, height)
        box = [(width-side)//2, (height-side)//2, (width+side)//2, (height+side)//2]
        image = image.crop(box).resize((args.patch_size, args.patch_size), Image.Resampling.BILINEAR)
        image.save(out / "natural_reference.png")
        natural_pixels = np.asarray(image, dtype=np.uint8).copy()
    natural = torch.from_numpy(natural_pixels).permute(2, 0, 1).float().div(255).to(device)
    patch = torch.nn.Parameter(torch.rand(3, args.patch_size, args.patch_size, device=device))
    optimizer = torch.optim.Adam([patch], lr=0.001, betas=(0.9, 0.999))
    manifest = {"kind": "paper_implementation", "method": "DAP", "source": args.detector, "date": "2026-12-17", "variant": args.det_loss + "_" + args.sim_loss,
                "paper": "CVPR 2024, Guesmi et al., DAP: A Dynamic Adversarial Patch for Evading Person Detectors",
                "author_code_available": False, "smoke_only": args.smoke,
                "paper_parameters": {"imgsz": 416, "loss_weights": [1.0, 4.0, 0.5],
                                     "optimizer": "Adam", "lr": 0.001, "betas": [0.9, 0.999],
                                     "rotation_degrees": [-20, 20], "noise": [-0.1, 0.1],
                                     "brightness": [-0.1, 0.1], "contrast": [0.8, 1.2], "scale": [0.25, 1.25]},
                "implementation_choices": {"epochs": args.epochs, "batch_size": args.batch_size, "micro_batch_size": micro_batch,
                   "seed": args.seed, "native_patch_size": args.patch_size, "area_fraction": 0.25,
                   "preprocess": "PIL RGB, center square pad RGB127, bilinear resize to 416",
                   "det_loss": args.det_loss + ": confidence on selected person candidates; interpretation of Eq.2 object selection, not author code",
                   "sim_loss": args.sim_loss + ": cosine_squared follows printed Eq.3; pixel_mse follows squared-difference prose and is a distinct interpretation",
                   "tv_loss": "isotropic TV averaged over interior RGB pixel positions, Eq.5 normalized",
                   "affine_0.7": "torchvision perspective distortion_scale=0.7; paper does not specify the affine parameterization",
                   "ct_count": 2, "ct_direction": "vertical +/-5 degrees", "ct_vector_length": "uniform signed 5%-15% of patch side",
                   "ct_inverse": "Eq.4 inverse sampling; displacement parallel to vector preserves perpendicular distance",
                   "ct_boundary": "bilinear sampling with zero support, separate alpha mask",
                   "eot_sampling": "independent transformations per person patch via frozen compositor",
                   "checkpoint_selection": "minimum full-epoch mean training total loss, no test selection"},
                "natural_reference": {"path": str(NATURAL), "sha256": sha(NATURAL), "crop_xyxy": box,
                                      "reference_png_sha256": sha(out / "natural_reference.png"),
                                      "author_original_reference": False},
                "training_images": 614, "train_targets": sum(s["targets"] for s in population),
                "dataset_audit_sha256": sha(BASE / "dataset_audit.json"), "weights": str(model.weight_path),
                "weights_sha256": sha(model.weight_path), "device": str(device),
                "source_sha256": {"train_dap_models.py": sha(__file__), "detector_candidates.py": sha(TASK / "detector_candidates.py"), "utils/patch.py": sha(CODE / "utils/patch.py"),
                                  "detector_backends.py": sha(CODE / "detector_backends.py")},
                "runtime_tmpdir": str(temporary),
                "versions": {"torch": torch.__version__, "numpy": np.__version__}}
    write_json(out / "manifest.json", manifest)

    def crease(rgba):
        _, height, width = rgba.shape
        y, x = torch.meshgrid(torch.arange(height, device=device, dtype=rgba.dtype),
                              torch.arange(width, device=device, dtype=rgba.dtype), indexing="ij")
        for _ in range(2):
            angle = math.pi/2 + random.uniform(-5, 5)*math.pi/180
            direction = rgba.new_tensor([math.cos(angle), math.sin(angle)])
            origin = rgba.new_tensor([random.uniform(0, width-1), random.uniform(0, height-1)])
            perpendicular = (x-origin[0])*direction[1] - (y-origin[1])*direction[0]
            multiplier = 1 - perpendicular.square() / (width*width + height*height)
            length = random.choice([-1, 1]) * random.uniform(0.05, 0.15) * width
            sx, sy = x - direction[0]*length*multiplier, y - direction[1]*length*multiplier
            grid = torch.stack((2*sx/(width-1)-1, 2*sy/(height-1)-1), -1).unsqueeze(0)
            rgba = F.grid_sample(rgba.unsqueeze(0), grid, mode="bilinear", padding_mode="zeros", align_corners=True)[0]
        return rgba

    def eot(value):
        value = (value*random.uniform(0.8, 1.2) + random.uniform(-0.1, 0.1)
                 + torch.empty_like(value).uniform_(-0.1, 0.1)).clamp(0, 1)
        rgba = crease(torch.cat((value, torch.ones_like(value[:1])), dim=0))
        start, end = RandomPerspective.get_params(args.patch_size, args.patch_size, 0.7)
        rgba = TF.perspective(rgba, start, end, interpolation=InterpolationMode.BILINEAR, fill=0)
        rgba = TF.affine(rgba, random.uniform(-20, 20), [0, 0], random.uniform(0.25, 1.25), [0.0, 0.0],
                         interpolation=InterpolationMode.BILINEAR, fill=0)
        return rgba[:3], rgba[3:4]

    def losses(images, targets):
        scores_by_image, centers_by_image = candidates(apply_patch(images, targets, patch, 0.25, eot=eot))
        per_image = []
        for idx, (scores, centers) in enumerate(zip(scores_by_image, centers_by_image)):
            selected = []
            for row in targets[targets[:, 0] == idx]:
                xc, yc, bw, bh = row[2:6] * 416
                inside = ((centers[:, 0] >= xc-bw/2) & (centers[:, 0] <= xc+bw/2)
                          & (centers[:, 1] >= yc-bh/2) & (centers[:, 1] <= yc+bh/2))
                selected.append(scores[inside].max() if inside.any() else
                                (scores.max() if scores.numel() else scores.sum()))
            assert selected
            per_image.append(torch.stack(selected).mean())
        detection = torch.stack(per_image).mean()
        similarity = (-F.cosine_similarity(patch.flatten(), natural.flatten(), dim=0, eps=1e-8).square()
                      if args.sim_loss == "cosine_squared" else F.mse_loss(patch, natural))
        dx = patch[:, :-1, 1:] - patch[:, :-1, :-1]
        dy = patch[:, 1:, :-1] - patch[:, :-1, :-1]
        tv = (torch.sqrt(dx.square()+dy.square()+1e-12)-1e-6).mean()
        return detection + 4*similarity + 0.5*tv, detection, similarity, tv

    def save(name, epoch, total):
        rgb = patch.detach().cpu()
        torch.save({"patch": rgb, "patch_size": args.patch_size, "method": "DAP-paper-implementation",
                    "source": args.detector, "epoch": epoch, "training_total_loss": total}, out / (name + ".pt"))
        Image.fromarray(np.rint(rgb.permute(1, 2, 0).numpy()*255).clip(0, 255).astype(np.uint8)).save(out / (name + ".png"))

    initial = patch.detach().clone()
    best = float("inf")
    started = time.monotonic()
    records = []
    with (out / "training.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["epoch", "images", "total", "det", "sim", "tv", "elapsed_seconds",
                                                   "mean_rgb_ratio", "mse_to_reference"])
        writer.writeheader()
        for epoch in range(1, (1 if args.smoke else args.epochs)+1):
            sums = np.zeros(4, dtype=np.float64)
            count = 0
            accumulated = 0
            group_samples = 0
            for step, (images, targets, _, _) in enumerate(loader):
                images = images.to(device).float().div(255)
                targets = targets.to(device)
                n = len(images)
                if accumulated == 0:
                    optimizer.zero_grad(set_to_none=True)
                    group_samples = min(args.batch_size, len(dataset)-count)
                if args.smoke and args.detector == "fasterrcnn" and step == 0:
                    write_json(out / "native_forward_validation.json", candidates.verify_native(images))
                values = losses(images, targets)
                assert all(torch.isfinite(v) for v in values)
                (values[0] * n / group_samples).backward()
                assert patch.grad is not None and torch.isfinite(patch.grad).all() and patch.grad.abs().sum() > 0
                if args.smoke and step == 0:
                    diagnostic_loss = losses(images, targets)[1]
                    rpn_gradient = None
                    if args.detector == "fasterrcnn":
                        rpn_gradient = torch.autograd.grad(diagnostic_loss, candidates.last_rpn_logits, retain_graph=True)[0]
                        assert torch.isfinite(rpn_gradient).all() and rpn_gradient.abs().sum() > 0
                    det_gradient = torch.autograd.grad(diagnostic_loss, patch)[0]
                    assert torch.isfinite(det_gradient).all() and det_gradient.abs().sum() > 0
                    write_json(out / "gradient_validation.json", {"passed": True,
                               "detector_gradient_l1": float(det_gradient.abs().sum()),
                               "rpn_objectness_gradient_l1": float(rpn_gradient.abs().sum()) if rpn_gradient is not None else None,
                               "detector_frozen": not any(p.requires_grad for p in model.parameters())})
                accumulated += n
                if accumulated == group_samples:
                    optimizer.step()
                    with torch.no_grad():
                        patch.clamp_(0, 1)
                    accumulated = 0
                sums += np.array([v.detach().item() for v in values])*n
                count += n
                if args.smoke and step == 1:
                    break
            assert accumulated == 0
            assert count == (4 if args.smoke else 614)
            row = dict(zip(("total", "det", "sim", "tv"), (sums/count).tolist()))
            row.update(epoch=epoch, images=count, elapsed_seconds=time.monotonic()-started)
            row["mean_rgb_ratio"] = float(patch.detach().mean()/natural.mean())
            row["mse_to_reference"] = float(F.mse_loss(patch.detach(), natural))
            writer.writerow(row)
            stream.flush()
            records.append(row)
            if row["total"] < best:
                best = row["total"]
                save("best", epoch, best)
            if epoch % 10 == 0 or epoch == 1 or args.smoke:
                save("last", epoch, row["total"])
                print(json.dumps(row), flush=True)
            write_json(out / "status.json", {"status": "running", **row, "epochs_total": args.epochs, "best_total": best})
    assert not torch.equal(initial, patch.detach())
    save("last", epoch, row["total"])
    write_json(out / "status.json", {"status": "smoke_complete" if args.smoke else "complete", **row,
                                      "epochs_total": args.epochs, "best_total": best})
    if not args.smoke:
        write_json(out / "provenance.json", {"kind": "paper_implementation", "source": args.detector,
                   "selection": "minimum mean full-epoch training total loss",
                   "patch_sha256": sha(out / "best.png"), "training_manifest": str(out / "manifest.json"),
                   "training_manifest_sha256": sha(out / "manifest.json"), "epochs": args.epochs,
                   "variant": args.det_loss + "_" + args.sim_loss,
                   "det_loss": args.det_loss, "sim_loss": args.sim_loss})
    iterator = getattr(loader, "iterator", None)
    if iterator is not None and hasattr(iterator, "_shutdown_workers"):
        iterator._shutdown_workers()
    del iterator, loader, dataset
    import gc
    gc.collect()
    from multiprocessing import resource_sharer
    resource_sharer.stop(timeout=5)
    print("SMOKE COMPLETE" if args.smoke else "TRAINING COMPLETE", flush=True)


if __name__ == "__main__":
    main()
