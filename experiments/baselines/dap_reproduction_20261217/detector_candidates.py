"""Native pre-NMS person candidates with input gradients for DAP training."""
from collections import OrderedDict
import torch
from torchvision.models.detection.rpn import concat_box_prediction_layers
from torchvision.ops import boxes as box_ops


class PersonCandidates:
    def __init__(self, backend):
        self.backend = backend
        self.last_logits = None
        self.last_rpn_logits = None

    def __call__(self, images):
        if self.backend.name != "fasterrcnn":
            prediction = self.backend(images)
            return list((prediction[..., 4] * prediction[..., 5]).unbind(0)), list(prediction[..., :2].detach().unbind(0))
        return self._faster(images)

    def _filter_rpn(self, proposals, objectness, shapes, counts):
        rpn = self.backend.detector.rpn
        objectness = objectness.reshape(len(proposals), -1)
        self.last_rpn_logits = objectness
        levels = torch.cat([torch.full((n,), i, dtype=torch.int64, device=objectness.device)
                            for i, n in enumerate(counts)]).reshape(1, -1).expand_as(objectness)
        indices = rpn._get_top_n_idx(objectness.detach(), counts)
        batch = torch.arange(len(proposals), device=objectness.device)[:, None]
        scores, levels, proposals = objectness[batch, indices].sigmoid(), levels[batch, indices], proposals[batch, indices]
        result_boxes, result_scores = [], []
        for boxes, values, level, shape in zip(proposals, scores, levels, shapes):
            boxes = box_ops.clip_boxes_to_image(boxes, shape)
            keep = box_ops.remove_small_boxes(boxes, rpn.min_size)
            boxes, values, level = boxes[keep], values[keep], level[keep]
            keep = torch.where(values >= rpn.score_thresh)[0]
            boxes, values, level = boxes[keep], values[keep], level[keep]
            keep = box_ops.batched_nms(boxes, values.detach(), level, rpn.nms_thresh)[:rpn.post_nms_top_n()]
            result_boxes.append(boxes[keep])
            result_scores.append(values[keep])
        return result_boxes, result_scores

    def _faster(self, images, verify_rpn=False):
        detector = self.backend.detector
        transformed, _ = detector.transform(list(images), None)
        assert all(tuple(shape) == tuple(images.shape[-2:]) for shape in transformed.image_sizes)
        features = detector.backbone(transformed.tensors)
        if isinstance(features, torch.Tensor):
            features = OrderedDict([("0", features)])
        feature_list = list(features.values())
        objectness_levels, regression_levels = detector.rpn.head(feature_list)
        anchors = detector.rpn.anchor_generator(transformed, feature_list)
        counts = [level[0].numel() for level in objectness_levels]
        objectness, regression = concat_box_prediction_layers(objectness_levels, regression_levels)
        proposals = detector.rpn.box_coder.decode(regression.detach(), anchors).view(len(images), -1, 4)
        boxes, rpn_scores = self._filter_rpn(proposals, objectness, transformed.image_sizes, counts)
        if verify_rpn:
            expected_boxes, expected_scores = detector.rpn.filter_proposals(proposals, objectness.detach(), transformed.image_sizes, counts)
            for actual, expected in zip(boxes, expected_boxes):
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
            for actual, expected in zip(rpn_scores, expected_scores):
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        pooled = detector.roi_heads.box_roi_pool(features, boxes, transformed.image_sizes)
        logits, regression = detector.roi_heads.box_predictor(detector.roi_heads.box_head(pooled))
        self.last_logits = logits
        probabilities = logits.softmax(-1)[:, 1]
        with torch.no_grad():
            decoded = detector.roi_heads.box_coder.decode(regression.detach(), boxes)[:, 1]
            decoded_by_image = decoded.split([len(boxes_i) for boxes_i in boxes])
            centers = [(box_ops.clip_boxes_to_image(boxes_i, shape)[:, :2] +
                        box_ops.clip_boxes_to_image(boxes_i, shape)[:, 2:]) * 0.5
                       for boxes_i, shape in zip(decoded_by_image, transformed.image_sizes)]
        probabilities = probabilities.split([len(boxes_i) for boxes_i in boxes])
        return [probability * rpn_score for probability, rpn_score in zip(probabilities, rpn_scores)], centers

    @torch.no_grad()
    def verify_native(self, images):
        if self.backend.name != "fasterrcnn":
            return {"applicable": False}
        captured = {}

        def capture(module, inputs, outputs):
            captured["logits"] = outputs[0].detach().clone()

        handle = self.backend.detector.roi_heads.box_predictor.register_forward_hook(capture)
        try:
            self.backend.detector(images)
        finally:
            handle.remove()
        self._faster(images, verify_rpn=True)
        torch.testing.assert_close(self.last_logits, captured["logits"], rtol=1e-5, atol=1e-6)
        self.backend.roi_logits = None
        return {"applicable": True, "passed": True, "rpn_proposals_and_scores_match_native": True,
                "roi_logits_match_native": True, "person_class_index": 1,
                "training_score": "RPN objectness sigmoid times pre-NMS ROI person softmax"}
