"""Train PNAP diffusion latents against frozen official DETR-R50."""

import argparse
import math
import os
import random
import time

from common import BASE, CODE, RUN, SD_PATH, read, runtime, sha, write

runtime()
import numpy as np
import torch
import torch.nn.functional as F
from detr_backend import DETRBackend
from pnap import PNAP, make_eot, regularizers
from PIL import Image
from utils.dataloaders import create_dataloader
from utils.general import check_dataset
from utils.patch import apply_patch


def save_patch(path, patch, metadata):
    path.parent.mkdir(parents=True, exist_ok=True)
    patch = patch.detach().cpu()
    torch.save({"patch": patch, **metadata}, path)
    pixels = np.rint(patch.permute(1, 2, 0).numpy().clip(0, 1)*255).astype(np.uint8)
    Image.fromarray(pixels).save(path.with_suffix(".png"))


def prepare():
    config = read(BASE / "protocol.json")
    config.update(method="PNAP diffusion latent optimization against DETR-R50", optimization_source="detr",
                  target_detector="detr", detection_loss="mean over images of max over 100 queries softmax(logits)[person COCO id=1]",
                  precision="float32; frozen SD 1.5 and DETR; activation recomputation",
                  adaptation="new DETR person-query loss; all PNAP diffusion, regularizer and optimizer settings preserved",
                  code_sha256={name: sha(RUN/name) for name in ["train.py", "common.py", "detr_backend.py"]},
                  shared_pnap_sha256=sha(BASE/"pnap.py"), detr_provenance=read(RUN/"evidence/detr_provenance.json"),
                  test_used_during_training=False)
    config.pop("patches", None)
    config.pop("extensions", None)
    if (RUN/"protocol.json").exists():
        assert read(RUN/"protocol.json") == config, "Training code/protocol changed"
    else:
        write(RUN/"protocol.json", config)
    audit = read(BASE/"dataset_audit.json")
    for entries in audit.values():
        for entry in entries:
            assert sha(entry["image"]) == entry["image_sha256"]
            assert sha(entry["label"]) == entry["label_sha256"]
    for name, digest in read(BASE/"evidence/sd15_provenance.json")["files"].items():
        assert sha(SD_PATH/name) == digest, name
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generator-device", default="cuda:1")
    parser.add_argument("--detector-device", default="cuda:0")
    parser.add_argument("--smoke-steps", type=int, default=0)
    args = parser.parse_args()
    config = prepare()
    output = RUN / ("smoke_train" if args.smoke_steps else "whitebox")
    output.mkdir(parents=True, exist_ok=True)
    if (output/"train_complete.json").exists():
        raise SystemExit("Completed training exists")
    if args.smoke_steps and (output/"training_state.pt").exists():
        raise SystemExit("Smoke training output already exists")
    seed = config["seed"]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    generator_device, detector_device = torch.device(args.generator_device), torch.device(args.detector_device)
    torch.cuda.set_device(generator_device)
    pn = PNAP(config, generator_device)
    initial = pn.initialize()
    save_patch(output/"patches/initial.pt", F.interpolate(initial[None], (300, 300), mode="bilinear", align_corners=False)[0],
               {"method": config["method"], "epoch": 0, "optimization_source": None})
    detector = DETRBackend(detector_device)
    nps, tv = regularizers(generator_device)
    eot = make_eot().to(detector_device)
    data = check_dataset(config["data_yaml"], autodownload=False)
    _, dataset = create_dataloader(data["train"], 640, 8, 32, workers=0, preprocess="advpatch", seed=seed)
    assert len(dataset) == 614
    optimizer = torch.optim.Adam([pn.latents], lr=0.001, amsgrad=True)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, "min", patience=50)
    state_path = output/"training_state.pt"
    best, start_epoch, step = math.inf, 0, 0
    detection_grad_norm, grad_norm = 0.0, 0.0
    if state_path.exists():
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        assert state["protocol_sha256"] == sha(RUN/"protocol.json")
        with torch.no_grad():
            pn.latents.copy_(state["latents"].to(generator_device))
        optimizer.load_state_dict(state["optimizer"]); scheduler.load_state_dict(state["scheduler"])
        best, start_epoch, step = state["best"], state["epoch"]+1, state["steps"]
        detection_grad_norm, grad_norm = state["detection_grad_norm"], state["grad_norm"]
        random.setstate(state["python_rng"]); np.random.set_state(state["numpy_rng"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["generator_cuda_rng"], generator_device)
        torch.cuda.set_rng_state(state["detector_cuda_rng"], detector_device)
        pn.generator.set_state(state["generator_rng"])
    started = time.monotonic()
    for epoch in range(start_epoch, 1 if args.smoke_steps else 500):
        epoch_started = time.monotonic()
        loader = torch.utils.data.DataLoader(dataset, batch_size=8, shuffle=True, num_workers=0,
            collate_fn=dataset.collate_fn, generator=torch.Generator().manual_seed(seed+epoch))
        sums, count = np.zeros(4), 0
        for images, targets, *_ in loader:
            images, targets = images.to(detector_device).float()/255, targets.to(detector_device)
            optimizer.zero_grad(set_to_none=True)
            native = pn.render()
            patch = F.interpolate(native[None], (300, 300), mode="bilinear", align_corners=False)[0].to(detector_device)
            attacked = apply_patch(images, targets, patch, frac=0.25, eot=eot)
            detection = detector.detection_loss(attacked).to(generator_device)
            nps_term, tv_term = 0.01*nps(native), 2.5*tv(native)
            loss = detection + nps_term + tv_term.clamp_min(0.1)
            assert torch.isfinite(loss), "Nonfinite training loss"
            if step == 0:
                probe = torch.autograd.grad(detection, pn.latents, retain_graph=True)[0]
                detection_grad_norm = float(probe.norm())
                assert torch.isfinite(probe).all() and detection_grad_norm > 0, "DETR gradient does not reach diffusion latent"
                del probe
            loss.backward()
            gradient = pn.latents.grad
            assert gradient is not None and torch.isfinite(gradient).all(), "Invalid latent gradient"
            grad_norm = float(gradient.norm())
            assert step != 0 or grad_norm > 0
            optimizer.step()
            values = [float(value.detach()) for value in [loss, detection, nps_term, tv_term]]
            sums += values; count += 1; step += 1
            if count == 1 or count % 10 == 0 or args.smoke_steps:
                status = {"epoch": epoch+1, "epochs": 500, "batch": count, "batches": 77,
                          "step": step, "loss": values[0], "detection": values[1], "latent_grad_norm": grad_norm,
                          "seconds": time.monotonic()-started, "smoke": bool(args.smoke_steps)}
                print(status, flush=True); write(output/"status.json", status)
            del loss, detection, native, patch, attacked, nps_term, tv_term
            if args.smoke_steps and count >= args.smoke_steps:
                break
        means = (sums/count).tolist()
        scheduler.step(means[0])
        improved = means[0] < best
        best = min(best, means[0])
        with torch.no_grad():
            patch = F.interpolate(pn.render()[None], (300, 300), mode="bilinear", align_corners=False)[0]
        metadata = {"method": config["method"], "optimization_source": "detr", "epoch": epoch+1,
                    "steps": step, "smoke": bool(args.smoke_steps), "latent": pn.latents.detach().cpu(),
                    "protocol_sha256": sha(RUN/"protocol.json")}
        save_patch(output/"patches/final.pt", patch, metadata)
        if improved:
            save_patch(output/"patches/best.pt", patch, metadata)
        state = {"epoch": epoch, "steps": step, "best": best, "latents": pn.latents.detach().cpu(),
                 "grad_norm": grad_norm, "detection_grad_norm": detection_grad_norm,
                 "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                 "python_rng": random.getstate(), "numpy_rng": np.random.get_state(), "torch_rng": torch.get_rng_state(),
                 "generator_cuda_rng": torch.cuda.get_rng_state(generator_device),
                 "detector_cuda_rng": torch.cuda.get_rng_state(detector_device), "generator_rng": pn.generator.get_state(),
                 "protocol_sha256": sha(RUN/"protocol.json")}
        temporary = output/"training_state.tmp"
        torch.save(state, temporary); temporary.replace(state_path)
        history = {"epoch": epoch+1, "steps": step, "loss": means, "best": best,
                   "epoch_seconds": time.monotonic()-epoch_started, "seconds": time.monotonic()-started}
        import json
        with (output/"history.jsonl").open("a") as stream:
            stream.write(json.dumps(history)+"\n")
        print("EPOCH_COMPLETE", history, flush=True)
    write(output/("smoke_complete.json" if args.smoke_steps else "train_complete.json"),
          {"passed": True, "epochs": epoch+1, "steps": step, "expected_steps": 500*77,
           "smoke": bool(args.smoke_steps), "best_training_loss": best, "detection_grad_norm": detection_grad_norm,
           "latent_grad_norm": grad_norm, "best_sha256": sha(output/"patches/best.pt"),
           "final_sha256": sha(output/"patches/final.pt"), "protocol_sha256": sha(RUN/"protocol.json"),
           "seconds": time.monotonic()-started, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")})


if __name__ == "__main__":
    main()
