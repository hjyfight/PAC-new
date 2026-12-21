"""Evaluate PNAP white-box and six-source black-box patches against DETR."""

import argparse
from pathlib import Path

from common import BASE, RUN, read, runtime, sha, write

runtime()
import torch
from detr_backend import DETRBackend
from eval_transfer import evaluate
from utils.dataloaders import create_dataloader
from utils.general import check_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["blackbox", "whitebox"], required=True)
    parser.add_argument("--device", default="cuda:5")
    parser.add_argument("--detector", choices=["detr", "yolov5s", "fasterrcnn"], default="detr")
    parser.add_argument("--snapshot", type=Path, help="explicit interim checkpoint directory")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_device(torch.device(args.device))
    config = read(BASE/"protocol.json")
    if args.detector == "detr":
        config.update(max_det=100, nms_iou=None)
    items = [{"id": "clean", "label": "Clean DETR", "optimization_source": None}]
    if args.mode == "whitebox":
        directory = RUN/"whitebox" if args.snapshot is None else args.snapshot.resolve()
        complete = read(directory/("train_complete.json" if args.snapshot is None else "snapshot.json"))
        assert complete["passed"]
        if args.snapshot is None:
            assert complete["epochs"] == 500 and complete["steps"] == 38500 and not complete["smoke"]
        for name in ["best", "final"]:
            path = directory/"patches"/(name+".pt")
            assert sha(path) == complete[name+"_sha256"]
            items.append({"id": "whitebox_"+name, "label": "PNAP DETR white-box "+name,
                          "optimization_source": "detr", "path": str(path), "sha256": sha(path)})
    else:
        for source in config["models"]:
            complete = read(BASE/"sources"/source/"train_complete.json")
            assert complete["epochs"] == 500 and complete["steps"] == 38500
            original = read(BASE/"sources"/source/"manifest.json")
            for name in ["best", "final"]:
                item = next(p for p in original["patches"] if p["id"] == "pnap_"+name)
                assert sha(item["path"]) == item["sha256"]
                items.append({**item, "id": source+"_"+name, "label": "PNAP "+source+" to DETR "+name})
    if args.detector == "detr":
        model = DETRBackend(args.device)
    else:
        from detector_backends import DetectorBackend
        model = DetectorBackend(args.detector, device=args.device, image_size=640, fused=True,
                                conf_threshold=config["conf_thres"], nms_iou=config["nms_iou"],
                                max_det=config["max_det"], cache_dir=RUN/"runtime/transfer_hub")
        assert sha(model.weight_path) == config["detectors"][args.detector]["sha256"]
    loader, _ = create_dataloader(check_dataset(config["data_yaml"])["val"], 640, 8, 32,
                                  workers=0, rect=False, shuffle=False, preprocess="advpatch")
    output = RUN/args.mode/"eval" if args.snapshot is None else directory/"eval"
    if args.detector != "detr":
        output = output.parent/"transfer_eval"/args.detector
    results = []
    for item in items:
        folder = output/item["id"]
        if (folder/"metrics.json").exists():
            result = read(folder/"metrics.json")
            assert result["images"] == 288 and result["targets"] == 589
            assert result["weights_sha256"] == sha(model.weight_path)
            if item["id"] != "clean":
                assert result["patch_sha256"] == item["sha256"]
            results.append(result)
        else:
            results.append(evaluate(model, loader, item, config, folder, sha(model.weight_path)))
    destination = RUN/args.mode if args.snapshot is None else directory
    if args.detector != "detr":
        destination = output
    write(destination/"evaluation_complete.json", {"passed": True, "mode": args.mode, "items": len(results),
                                                   "results": results, "detector": args.detector,
                                                   "postprocessing": "native; no NMS; 100 queries" if args.detector == "detr" else "native common NMS"})


if __name__ == "__main__":
    main()
