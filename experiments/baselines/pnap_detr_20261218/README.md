# PNAP-DETR 实验

- [DETR 训练 PNAP 的三模型表与 clean 对照](whitebox/three_detector_report.md)：YOLOv5s、Faster R-CNN、DETR 使用同一张 best 补丁；[逐模型 CSV](whitebox/three_detector_results.csv)。

用户要求：白盒和黑盒都做，先给 10 轮白盒结果。现已完成全部 500 轮、38500 次更新及最终评测，独立审计通过。

- [10 轮白盒和黑盒报告](replay_e010/report.md)
- [指标 CSV](replay_e010/results.csv)
- [独立审计](replay_e010/audit.json)
- [500 轮最终报告](whitebox/report.md)与[完整指标 CSV](whitebox/results.csv)。
- [500 轮独立审计](whitebox/audit.json)，[最新报告](report.md)。
- [训练进度](whitebox/status.json)、[训练记录](whitebox/history.jsonl)、[日志](train.log)。

使用官方 Facebook DETR-R50 COCO 权重；源码提交和权重哈希在 evidence/detr_provenance.json。仅训练 PNAP 的 SD 1.5 潜变量，冻结检测器与生成器权重，沿用已有 PNAP 参数，并新增 DETR person-query 最大概率检测损失。该实验是工程新增 DETR 适配，不声称复刻未核实的 PNAP 原论文 DETR 数字。

主 mAP 为官方 COCOeval，DETR 原生解码且无 NMS；ASR 使用 conf/IoU=0.5 的 clean 条件检出 GT。图像指标采用统一原始浮点补丁、人体 ROI/有效整图协议。模型、补丁、训练来源、ASR 计数和聚合均保存可复核证据。

完整训练在 GPU 6/7 完成，自动评测在 GPU 5 完成；全部训练和评测进程均已结束。10 轮结果通过同种子独立重放获得，保留在 replay_e010。

复现入口（从 PAC-yolo 根目录，已存在输出会校验或保留）：

```bash
env CUDA_VISIBLE_DEVICES=6,7 experiments/baselines/pnap_yolo_20261102/.venv/bin/python -u experiments/baselines/pnap_detr_20261218/train.py
python experiments/baselines/pnap_detr_20261218/evaluate.py --mode blackbox --device cuda:5
python experiments/baselines/pnap_detr_20261218/coco_evaluate.py --mode blackbox --device cuda:5
python experiments/baselines/pnap_detr_20261218/report.py --directory experiments/baselines/pnap_detr_20261218/replay_e010
```
