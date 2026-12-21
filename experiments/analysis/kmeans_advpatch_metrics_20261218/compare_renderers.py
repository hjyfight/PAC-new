"""Check CPU/GPU patch interpolation as the source of baseline AP differences."""

import sys

from run_experiment import CODE, OUT, PREVIOUS, ROOT, read, write_json

sys.path.insert(0, str(CODE))
import torch
from detector_backends import DetectorBackend
from utils.dataloaders import create_dataloader
from utils.general import check_dataset, scale_boxes, xywh2xyxy
from utils.metrics import ap_per_class, process_batch
from utils.patch import apply_patch, load_patch


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.cuda.set_device(6)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda:6")
    config = read(ROOT / "experiments/baselines/tsea_nap_20260912/manifest.json")
    item = read(PREVIOUS / "protocol.json")["artifacts"]["yolov5s"]["advpatch"]
    patch = load_patch(ROOT / item["path"])
    model = DetectorBackend("yolov5s", device=device, fused=True, cache_dir=OUT / "runtime/detector_hub")
    loader, _ = create_dataloader(check_dataset(config["data_yaml"])["val"], 640, 8, 32,
                                  workers=0, rect=False, shuffle=False, preprocess="advpatch")
    stats = {key: [] for key in ["cpu", "gpu"]}
    iouv = torch.linspace(0.5, 0.95, 10, device=device)
    max_error, unequal_images = 0.0, 0
    model.predict(torch.zeros(1, 3, 640, 640, device=device))
    for images, targets, paths, shapes in loader:
        clean = images.float() / 255
        cpu = apply_patch(clean, targets, patch, 0.25)
        gpu = apply_patch(clean.to(device), targets.to(device), patch.to(device), 0.25)
        error = (cpu - gpu.cpu()).abs()
        max_error = max(max_error, float(error.max()))
        unequal_images += int(error.reshape(len(images), -1).amax(1).gt(0).sum())
        labels = targets.to(device).clone()
        labels[:, 2:] *= 640
        for key, inputs in [("cpu", cpu.to(device)), ("gpu", gpu)]:
            for index, prediction in enumerate(model.predict(inputs)):
                local = labels[labels[:, 0] == index, 1:]
                native = prediction.clone()
                scale_boxes((640, 640), native[:, :4], shapes[index][0], shapes[index][1])
                boxes = xywh2xyxy(local[:, 1:5])
                scale_boxes((640, 640), boxes, shapes[index][0], shapes[index][1])
                local_native = torch.cat((local[:, :1], boxes), 1)
                correct = process_batch(native, local_native, iouv) if len(prediction) else torch.zeros((0, 10), dtype=torch.bool, device=device)
                stats[key].append((correct.cpu(), prediction[:, 4].cpu(), prediction[:, 5].cpu(), local[:, 0].cpu()))
    result = {"images": 288, "max_rgb_tensor_error": max_error, "unequal_images": unequal_images,
              "historical_map50_pct": item["existing_wb_map50_pct"]}
    for key, values in stats.items():
        combined = [torch.cat(items).numpy() for items in zip(*values)]
        _, _, _, _, _, ap, _ = ap_per_class(*combined, plot=False, names={0: "person"})
        result[key + "_map50_pct"] = float(ap[:, 0].mean()) * 100
    write_json(OUT / "renderer_comparison.json", result)
    print(result)


if __name__ == "__main__":
    main()
