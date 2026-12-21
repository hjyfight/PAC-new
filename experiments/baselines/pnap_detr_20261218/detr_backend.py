"""Native DETR COCO predictions and a differentiable person-score objective."""

import importlib
import sys
import types

from common import RUN, read, sha
import torch
from torch import nn


class DETRBackend(nn.Module):
    def __init__(self, device="cuda:0", weights=None, conf_threshold=0.001):
        super().__init__()
        from torchvision.models import resnet50
        from utils.general import coco80_to_coco91_class

        self.name = "detr"
        self.device = torch.device(device)
        self.weight_path = RUN / "weights/detr-r50-e632da11.pth" if weights is None else weights
        provenance = read(RUN / "evidence/detr_provenance.json")
        assert sha(self.weight_path) == provenance["weight_sha256"]
        source = RUN / "runtime/detr_source"
        sys.path.insert(0, str(source))
        package = types.ModuleType("pnap_detr_vendor")
        package.__path__ = [str(source)]
        sys.modules[package.__name__] = package
        backbone = importlib.import_module("pnap_detr_vendor.models.backbone")
        position = importlib.import_module("pnap_detr_vendor.models.position_encoding")
        transformer = importlib.import_module("pnap_detr_vendor.models.transformer")
        detr = importlib.import_module("pnap_detr_vendor.models.detr")
        self.nested_tensor = importlib.import_module("util.misc").NestedTensor
        # Full DETR weights include the backbone; no separate ImageNet download.
        resnet = resnet50(weights=None, replace_stride_with_dilation=[False, False, False],
                          norm_layer=backbone.FrozenBatchNorm2d)
        feature_backbone = backbone.BackboneBase(resnet, True, 2048, False)
        joiner = backbone.Joiner(feature_backbone, position.PositionEmbeddingSine(128, normalize=True))
        joiner.num_channels = 2048
        self.detector = detr.DETR(joiner, transformer.Transformer(d_model=256, return_intermediate_dec=True),
                                  num_classes=91, num_queries=100)
        checkpoint = torch.load(self.weight_path, map_location="cpu", weights_only=False)
        self.detector.load_state_dict(checkpoint["model"], strict=True)
        self.postprocessor = detr.PostProcess()
        self.detector.eval().requires_grad_(False)
        self.conf_threshold = conf_threshold
        self.source = "facebookresearch/detr ResNet-50, official COCO checkpoint, native DETR without NMS"
        mapping = torch.full((92,), -1, dtype=torch.long)
        mapping[torch.tensor(coco80_to_coco91_class())] = torch.arange(80)
        self.register_buffer("coco91_to_80", mapping)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])
        self.to(self.device)
        self.eval()

    def forward(self, images):
        normalized = (images - self.mean) / self.std
        mask = torch.zeros((len(images), *images.shape[-2:]), dtype=torch.bool, device=images.device)
        return self.detector(self.nested_tensor(normalized, mask))

    def detection_loss(self, images):
        """Suppress the strongest person query in each image, averaged over images."""
        return self(images)["pred_logits"].softmax(-1)[..., 1].amax(dim=1).mean()

    def predict(self, images):
        output = self(images)
        scores, category_ids = output["pred_logits"].softmax(-1)[..., :-1].max(-1)
        classes = self.coco91_to_80[category_ids]
        cx, cy, width, height = output["pred_boxes"].unbind(-1)
        boxes = torch.stack((cx-width/2, cy-height/2, cx+width/2, cy+height/2), -1)
        boxes *= images.new_tensor([images.shape[-1], images.shape[-2]]*2)
        predictions = []
        for box, score, label in zip(boxes, scores, classes):
            valid = (label >= 0) & (score >= self.conf_threshold)
            predictions.append(torch.cat((box[valid], score[valid, None], label[valid, None].to(box.dtype)), 1))
        return predictions
