# PNAP-DETR 白盒与黑盒实验

白盒预算：10 轮，770 次更新。这是明确标注预算的中间白盒实验，完整 500 轮训练继续。

DETR 干净图：mAP50=86.7503%，mAP50:95=35.0776%。

白盒：针对 DETR 优化 PNAP 的 SD 1.5 潜变量。best 按训练轮均总损失选择，final 固定为预算的最后一轮。三项隐蔽性指标以下使用人体 ROI，先平均每图内人体，再对 288 图平均。

| 检查点 | mAP50 ↓ (%) | mAP50:95 ↓ (%) | ASR ↑ (%) | PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|---:|---:|---:|
| best | 79.3028 | 30.7358 | 4.0293 | 13.8332 | 0.730295 | 0.287664 |
| final | 79.3401 | 30.9032 | 4.0293 | 13.8500 | 0.730157 | 0.286335 |

去 padding 的有效整图：

| 检查点 | PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|
| best | 21.8176 | 0.956435 | 0.049752 |
| final | 21.8343 | 0.956402 | 0.049487 |

黑盒：六个已完成 500 轮的 PNAP 训练源，各自 best 补丁迁移到 DETR。

| 训练源 → DETR | mAP50 ↓ (%) | mAP50:95 ↓ (%) | ASR ↑ (%) |
|---|---:|---:|---:|
| yolov2 | 84.8201 | 32.5124 | 2.0147 |
| yolov3 | 82.2118 | 33.9699 | 3.2967 |
| yolov4 | 65.9118 | 26.5583 | 10.6227 |
| yolov5s | 81.2039 | 31.8935 | 4.3956 |
| yolov5m | 57.5179 | 23.1094 | 13.1868 |
| fasterrcnn | 73.5247 | 30.9918 | 10.0733 |
| 六源均值 | 74.1984 | 29.8392 | 7.2650 |

模型：官方 Facebook DETR-R50，6 层编码器/6 层解码器、100 个查询，官方 COCO 权重，固定源码提交和 SHA-256 见 evidence/detr_provenance.json。原生解码、无 NMS。

数据：INRIA Train614/Test288，测试 589 个人体。原尺寸 RGB127 居中填充，再 PIL 双线性缩放 640；GT 框中心贴方形补丁，面积为框的 25%；测试 EOT 关闭。

PNAP：冻结 SD 1.5 UNet/VAE/文本编码器，只训练 1×4×64×64 潜变量；50 步初始化、[601,401,201,1] 四步 DDIM、guidance=7、原 Pomeranian prompt。Adam AMSGrad，lr=0.001；检测损失 + 0.01×NPS + max(2.5×TV,0.1)，float32。

DETR 检测损失是逐图最大 person 查询概率的均值。这是新增的 DETR 适配目标，不能称为已核实 PNAP 论文中的 DETR 设置。

主 mAP 使用官方 pycocotools COCOeval：person 类、IoU 0.50:0.95、101 个 recall 采样点、maxDets=100。DETR 的无 NMS 查询采用置信度排序匹配；旧 YOLO AP 匹配口径仅保留在 eval/ 中作诊断，不作为主结果。

ASR：clean 下 conf≥0.5、IoU≥0.5 检出的 GT，在贴补丁后漏检的比例；一对一匹配，分母固定为 clean 检出的 GT。mAP 与 ASR 是不同统计量。

PSNR/SSIM 计算于实际贴图 float32 RGB 转 float64；SSIM 为 11×11 高斯窗口、sigma=1.5、总体协方差、RGB 平均。LPIPS 为官方 AlexNet v0.1；人体 ROI bicubic 224×224，align_corners=False。

当前白盒结果路径：experiments/baselines/pnap_detr_20261218/replay_e010。results.csv 保存完整指标；coco_eval/ 保存原生预测和官方 AP，eval/ 保存 ASR 计数，quality/ 保存逐图、逐人指标和精确 float32 样例。

500 轮训练与自动评测状态见 whitebox/status.json、train.log、whitebox/history.jsonl 和 full_controller.log。完整训练结束后会自动评测并更新最终报告；中间报告单独保留。
