"""Official COCO AP for native, NMS-free DETR predictions on INRIA Test288."""

import argparse
import copy

from common import BASE, RUN, read, runtime, sha, write

runtime()
import torch
from detr_backend import DETRBackend
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from utils.dataloaders import create_dataloader
from utils.general import check_dataset, scale_boxes, xywh2xyxy
from utils.patch import apply_patch, load_patch


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["blackbox", "whitebox"], required=True)
    parser.add_argument("--device", default="cuda:5")
    parser.add_argument("--detector", choices=["detr", "yolov5s", "fasterrcnn"], default="detr")
    parser.add_argument("--patch", help="evaluate one fixed white-box checkpoint, including an explicitly labeled interim checkpoint")
    from pathlib import Path
    parser.add_argument("--snapshot", type=Path, help="frozen interim white-box directory")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    config = read(BASE/"protocol.json")
    if args.snapshot:
        directory = args.snapshot.resolve()
        frozen = read(directory/"snapshot.json")
        assert frozen["passed"] and args.mode == "whitebox"
        items = [{"id": "clean", "label": "Clean"}]
        for name in ["best", "final"]:
            path = directory/"patches"/(name+".pt")
            assert sha(path) == frozen[name+"_sha256"]
            items.append({"id": "whitebox_"+name, "label": "PNAP DETR interim "+name, "path": str(path), "sha256": sha(path), "optimization_source": "detr"})
        output = directory/"coco_eval"
    elif args.patch:
        from pathlib import Path
        patch_path = Path(args.patch).resolve()
        items = [{"id": "clean", "label": "Clean"}, {"id": "whitebox_interim", "label": "PNAP DETR interim",
                  "path": str(patch_path), "sha256": sha(patch_path), "optimization_source": "detr"}]
        output = RUN/"interim_eval"/patch_path.parent.parent.name
    else:
        old = read(RUN/args.mode/"evaluation_complete.json")["results"]
        items = [{"id": row["patch_id"], "path": row["patch"], "sha256": row["patch_sha256"],
                  "optimization_source": row["optimization_source"], "label": row["patch_label"]} for row in old]
        output = RUN/args.mode/"coco_eval"
    output.mkdir(parents=True, exist_ok=True)
    if args.detector == "detr":
        model = DETRBackend(device)
    else:
        output = output.parent/"transfer_coco"/args.detector
        output.mkdir(parents=True, exist_ok=True)
        from detector_backends import DetectorBackend
        model = DetectorBackend(args.detector, device=device, image_size=640, fused=True,
                                conf_threshold=config["conf_thres"], nms_iou=config["nms_iou"],
                                max_det=config["max_det"], cache_dir=RUN/"runtime/transfer_hub")
        assert sha(model.weight_path) == config["detectors"][args.detector]["sha256"]
    loader, _ = create_dataloader(check_dataset(config["data_yaml"])["val"], 640, 8, 32,
                                  workers=0, rect=False, shuffle=False, preprocess="advpatch")
    results = []
    ground_truth = None
    for item in items:
        folder = output/item["id"]
        if (folder/"metrics.json").exists():
            result = read(folder/"metrics.json")
            assert result["patch_sha256"] == item.get("sha256") and result["weights_sha256"] == sha(model.weight_path)
            results.append(result)
            continue
        patch = None
        if item["id"] != "clean":
            assert sha(item["path"]) == item["sha256"]
            patch = load_patch(item["path"], device=device)
        images_record, annotations, predictions_record = [], [], []
        image_id = 0
        for images, targets, paths, shapes in loader:
            images, targets = images.to(device).float()/255, targets.to(device)
            if patch is not None:
                images = apply_patch(images, targets, patch, 0.25)
            predictions = model.predict(images)
            targets[:, 2:] *= 640
            for index, prediction in enumerate(predictions):
                image_id += 1
                native = prediction[prediction[:, 5] == 0].clone()
                scale_boxes((640, 640), native[:, :4], shapes[index][0], shapes[index][1])
                labels = targets[targets[:, 0] == index, 1:]
                boxes = xywh2xyxy(labels[:, 1:])
                scale_boxes((640, 640), boxes, shapes[index][0], shapes[index][1])
                height, width = shapes[index][0]
                images_record.append({"id": image_id, "width": width, "height": height, "file_name": paths[index]})
                for box in boxes.cpu().tolist():
                    x0, y0, x1, y1 = box
                    annotations.append({"id": len(annotations)+1, "image_id": image_id, "category_id": 1,
                                        "bbox": [x0, y0, x1-x0, y1-y0], "area": (x1-x0)*(y1-y0), "iscrowd": 0})
                for box in native.cpu().tolist():
                    x0, y0, x1, y1, score, _ = box
                    predictions_record.append({"id": len(predictions_record)+1, "image_id": image_id, "category_id": 1,
                                               "bbox": [x0, y0, x1-x0, y1-y0], "area": (x1-x0)*(y1-y0),
                                               "score": score, "iscrowd": 0})
        assert image_id == 288 and len(annotations) == 589
        dataset = {"info": {}, "images": images_record, "annotations": annotations,
                   "categories": [{"id": 1, "name": "person"}]}
        if ground_truth is None:
            ground_truth = dataset
            write(output/"ground_truth.json", dataset)
        else:
            assert dataset == ground_truth
        gt, dt = COCO(), COCO()
        gt.dataset = copy.deepcopy(dataset); gt.createIndex()
        dt.dataset = {**dataset, "annotations": predictions_record}; dt.createIndex()
        evaluator = COCOeval(gt, dt, "bbox")
        evaluator.params.catIds = [1]
        evaluator.params.imgIds = list(range(1, 289))
        evaluator.params.maxDets = [1, 10, 100]
        evaluator.evaluate(); evaluator.accumulate(); evaluator.summarize()
        result = {"detector": args.detector, "patch_id": item["id"], "patch_label": item["label"],
                  "optimization_source": item.get("optimization_source"), "images": 288, "targets": 589,
                  "metric": "official pycocotools COCOeval bbox, category person, area all, maxDets=100",
                  "map50_pct": float(evaluator.stats[1])*100, "map50_95_pct": float(evaluator.stats[0])*100,
                  "ar100_pct": float(evaluator.stats[8])*100, "patch": item.get("path"),
                  "patch_sha256": item.get("sha256"), "weights_sha256": sha(model.weight_path),
                  "predictions": len(predictions_record), "score_threshold": 0.001, "nms": args.detector != "detr"}
        write(folder/"predictions.json", predictions_record)
        write(folder/"metrics.json", result)
        results.append(result)
        print("COCO_RESULT", result, flush=True)
    write(output/"complete.json", {"passed": True, "results": results, "items": len(results)})


if __name__ == "__main__":
    main()
