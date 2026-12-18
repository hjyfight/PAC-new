# Clean det-mAP measurement

Six detectors, INRIA positive test images: 288 images and 589 human-annotated person boxes.

Reference: person boxes from the first independent clean inference. Target: the second independent clean inference.
Scorer: the unmodified T-SEA Cartucho/VOC2012 AP implementation at IoU 0.5.
Current PAC settings retained: 640 square input, RGB127 padding then PIL bilinear resize, confidence 0.001, NMS IoU 0.6, max_det 300, batch 8. No patch and no test EOT.

| Detector | Clean det-mAP (%) | Clean true-GT AP50 (%) | Reference prediction boxes |
|---|---:|---:|---:|
| yolov2 | 100.00 | 95.03 | 11029 |
| yolov3 | 100.00 | 96.90 | 11061 |
| yolov4 | 100.00 | 95.29 | 10661 |
| yolov5s | 100.00 | 95.70 | 13300 |
| yolov5m | 100.00 | 96.07 | 11408 |
| fasterrcnn | 100.00 | 97.32 | 13866 |
| Average (6) | 100.00 | 96.05 | -- |

All six pairs of independent inference outputs were identical. The true-GT AP50 values exactly reproduce the existing clean metrics.

The 100% det-mAP is a self-reference control. It does not mean perfect detection of human-annotated persons: false detections in the reference predictions are also treated as reference objects.

This measures the requested det-mAP reference convention under the current PAC configuration. It is not a replay of the complete T-SEA default 416/0.5/0.45 evaluation pipeline.

Artifacts: summary.csv, summary.json, protocol.json, status.json, verification.json, run.log, and per-model prediction/reference labels.
