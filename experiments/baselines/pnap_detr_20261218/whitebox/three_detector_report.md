# DETR 训练的 PNAP：三目标检测器结果

同一张 PNAP best 补丁：DETR 作为训练源，完成 500 轮、38500 次更新；best 按训练损失选择。YOLOv5s、Faster R-CNN 为黑盒迁移，DETR 为白盒。

主结果统一采用官方 COCOeval 的 person 类 mAP50（%），maxDets=100。全部单元使用 INRIA Test288、589 个人体、640 输入、人框中心面积 25% 补丁、无测试 EOT。

| 方法 | YOLOv5s | Faster R-CNN | DETR | Avg. |
|---|---:|---:|---:|---:|
| Clean | 95.2517 | 96.8532 | 86.7503 | 92.9517 |
| PNAP | 30.5879 | 65.6538 | 75.9366 | 57.3928 |
| 下降（百分点） | 64.6638 | 31.1994 | 10.8137 | 35.5590 |

ASR：clean 下 conf/IoU=0.5 检出的 GT 在贴补丁后漏检比例。

| 目标 | ASR (%) | 漏检/clean 检出 |
|---|---:|---:|
| yolov5s | 54.1522 | 313/578 |
| fasterrcnn | 8.9194 | 52/583 |
| detr | 5.1282 | 28/546 |

旧工程 YOLO AP 匹配口径，保留作诊断：

| 方法 | YOLOv5s | Faster R-CNN | DETR | Avg. |
|---|---:|---:|---:|---:|
| Clean | 95.7024 | 97.3218 | 54.1695 | 82.3979 |
| PNAP | 30.7016 | 65.8354 | 26.2487 | 40.9286 |

DETR 无 NMS 的重复查询使旧 YOLO AP 的匹配口径与官方 COCOeval 存在明显差异，因此主结果使用官方口径。截图 Table S1 的其他方法只有论文表值，未核实其完整 AP 实现、权重和输入协议；不能把本次官方 PNAP 行与这些旧值直接混表比较。

三列补丁 SHA-256 完全一致：`1ee71303693fb42260a20cb7c86bb7859929cd9e850a5dce50cc32fb376ae689`。原始官方 AP、预测及 clean 对照保存在 coco_eval/ 和 transfer_coco/；ASR 计数及旧工程 AP 在 eval/ 和 transfer_eval/。
