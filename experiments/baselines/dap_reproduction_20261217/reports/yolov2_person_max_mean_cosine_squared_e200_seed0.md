已完成 DAP 论文解释版本 person_max_mean_cosine_squared 的 200 轮 YOLOv2 训练和全量评测。

作者公开 DAP 实现尚未取得。person_max_mean 在每个 GT 人体框内选最高 person confidence，再逐人体→逐图平均；cosine_squared 保留印刷负平方余弦，pixel_mse 对应论文平方像素差的文字描述。这些解释分开记录，不能直接宣称作者原始实现。

训练：614 图，416×416 输入，300×300 补丁，loss weights=1/4/0.5，Adam lr=0.001，seed=0。评测：288 图、589 人体，640×640 冻结协议，patch area=0.25，EOT 关闭，人体 ROI 逐人体→逐图平均。

| 区域 | PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|
| content_rect | 22.9465 | 0.953984 | 0.053278 |
| person_roi_per_image | 14.9262 | 0.718159 | 0.293847 |

| 输入 | AP50 ↓ (%) | 条件 ASR ↑ (%) |
|---|---:|---:|
| clean | 95.0265 | 0.0000 |
| natural_reference | 55.3532 | 42.1239 |
| dap | 49.2664 | 45.4867 |

攻击核验使用真实 INRIA GT，论文使用干净检测器预测作为参考，AP 数字不可直接对齐。外观指标不能单独证明人眼隐蔽性或有效攻击。

训练目录：runs/yolov2_person_max_mean_cosine_squared_e200_seed0/；指标：metrics/yolov2_person_max_mean_cosine_squared_e200_seed0/；攻击核验：attack/yolov2_person_max_mean_cosine_squared_e200_seed0/。
