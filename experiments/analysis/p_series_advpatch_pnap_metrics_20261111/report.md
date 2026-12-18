已完成 PAC-P1、PAC-P2、AdvPatch 和 PNAP-YOLO 的 PSNR、SSIM、LPIPS 全量计算。

日期：2026-11-11。使用当前主表按训练损失选择的 best；六个训练来源各四个补丁，共 24 个补丁。每个补丁覆盖 INRIA Test288/589 人体，累计 6912 个图像–方法对。P1/P2 沿用固定 Bc1/Bc2。

主要结果为人体 ROI：先平均每张图中所有有效人体 ROI，再对 288 张图片等权平均；下表再对六个固定训练来源等权平均。六来源不是六个随机训练种子，外观指标也不需要为同一图像在不同目标检测器上重复计算。

| 方法 | PSNR ↑（dB） | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|
| AdvPatch | 14.8629 | 0.711994 | 0.312752 |
| PAC-P1 | 15.3184 | 0.717628 | 0.293479 |
| PAC-P2 | 15.3231 | 0.715167 | 0.282999 |
| PNAP-YOLO | 13.4725 | 0.708627 | 0.326947 |

你此前关注的 YOLOv5s 来源（AdvPatch s000、seed 1788272031，攻击 AP50 30.40）对应的单独人体 ROI 结果为：

| 方法 | PSNR ↑（dB） | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|
| AdvPatch | 15.0119 | 0.716033 | 0.302072 |
| PAC-P1 | 15.4339 | 0.722715 | 0.285068 |
| PAC-P2 | 15.5989 | 0.718636 | 0.273703 |
| PNAP-YOLO | 13.6789 | 0.722461 | 0.314772 |

按各训练来源展开的完整人体 ROI 结果如下。

| 来源 | 方法 | PSNR ↑（dB） | SSIM ↑ | LPIPS ↓ |
|---|---|---:|---:|---:|
| yolov2 | AdvPatch | 13.8531 | 0.700175 | 0.357774 |
| yolov2 | PAC-P1 | 14.7616 | 0.705631 | 0.338592 |
| yolov2 | PAC-P2 | 14.7176 | 0.704100 | 0.307855 |
| yolov2 | PNAP-YOLO | 13.3653 | 0.711313 | 0.318260 |
| yolov3 | AdvPatch | 15.4002 | 0.713697 | 0.305288 |
| yolov3 | PAC-P1 | 15.7480 | 0.718278 | 0.286056 |
| yolov3 | PAC-P2 | 15.6471 | 0.715941 | 0.280267 |
| yolov3 | PNAP-YOLO | 13.6344 | 0.704127 | 0.339540 |
| yolov4 | AdvPatch | 14.7995 | 0.713977 | 0.304861 |
| yolov4 | PAC-P1 | 14.9912 | 0.720366 | 0.285032 |
| yolov4 | PAC-P2 | 15.1761 | 0.719414 | 0.278138 |
| yolov4 | PNAP-YOLO | 13.2120 | 0.703356 | 0.342283 |
| yolov5s | AdvPatch | 15.0119 | 0.716033 | 0.302072 |
| yolov5s | PAC-P1 | 15.4339 | 0.722715 | 0.285068 |
| yolov5s | PAC-P2 | 15.5989 | 0.718636 | 0.273703 |
| yolov5s | PNAP-YOLO | 13.6789 | 0.722461 | 0.314772 |
| yolov5m | AdvPatch | 15.1055 | 0.709285 | 0.304548 |
| yolov5m | PAC-P1 | 15.6227 | 0.715026 | 0.277558 |
| yolov5m | PAC-P2 | 15.5077 | 0.711185 | 0.278430 |
| yolov5m | PNAP-YOLO | 12.9149 | 0.701355 | 0.348073 |
| fasterrcnn | AdvPatch | 15.0073 | 0.718796 | 0.301968 |
| fasterrcnn | PAC-P1 | 15.3528 | 0.723753 | 0.288568 |
| fasterrcnn | PAC-P2 | 15.2912 | 0.721729 | 0.279599 |
| fasterrcnn | PNAP-YOLO | 14.0297 | 0.709150 | 0.298756 |

整图结果同时提供两种范围：完整 640×640 画布包含人工灰色 padding；content_rect 排除 padding，边界仍可能有缩放滤波混合。人体 ROI 为主要结果。

去掉 padding 的有效整图，六来源均值：

| 方法 | PSNR ↑（dB） | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|
| AdvPatch | 22.8746 | 0.952798 | 0.057220 |
| PAC-P1 | 23.3194 | 0.953798 | 0.052837 |
| PAC-P2 | 23.3195 | 0.953345 | 0.051509 |
| PNAP-YOLO | 21.4926 | 0.952386 | 0.058757 |

完整 640×640 画布，六来源均值：

| 方法 | PSNR ↑（dB） | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|
| AdvPatch | 24.1107 | 0.964578 | 0.042780 |
| PAC-P1 | 24.5555 | 0.965332 | 0.039498 |
| PAC-P2 | 24.5556 | 0.964991 | 0.038513 |
| PNAP-YOLO | 22.7287 | 0.964265 | 0.043908 |

参考图是同一张干净图，所有方法使用相同中心位置、人体框 25% 面积和冻结贴图器，测试 EOT 关闭。计算使用 float32 渲染张量；PSNR/SSIM 转 float64，未用 PNG 或论文拼图。

PSNR 以 RGB [0,1]、data_range=1 计算；SSIM 为 11×11 高斯窗口、σ=1.5、RGB 通道平均、总体协方差。LPIPS 使用官方 AlexNet/v0.1、lpips==0.1.4；输入映射并截断到 [-1,1]，人体 ROI 双三次缩放至 224×224（align_corners=False），整图不额外缩放。

SSIM 共同 ROI 排除规则为宽高至少 11 像素：589 个 GT 中 589 个有效；排除 0 个。每幅图至少一个有效 ROI。

[paired_differences.csv](paired_differences.csv) 给出 P1/P2 相对 AdvPatch、PNAP 的配对差值及 95% 区间，Δ=PAC−对照；PSNR/SSIM 正差更接近干净参考，LPIPS 负差更接近。按图片配对 bootstrap 2000 次；总体差值先在六来源内按同图平均再重采样。区间不包含训练随机性，也未建模未标注的场景聚类。

这些分数度量相对干净图的变化；固定色板结果不能单独证明背景取色适配或人眼隐蔽性。当前没有新增人评或环境取色实验，也未重训或重新计算攻击指标。

五图一致性检查覆盖 45 个 PSNR、45 个 SSIM、30 个 LPIPS 数值；渲染输入与旧保存张量完全一致。CPU 线程和 cuDNN TF32 设置按旧试测对齐，LPIPS 小幅批量计算误差记录于 [smoke_validation.json](smoke_validation.json)。

所有 24 个补丁和 288 对图像/标签均核对 SHA256，渲染时逐对检查补丁支持区域外完全不变；逐人体→逐图→逐来源→总体的平均值已独立复核。

可查看 [人体 ROI 汇总](comparison_roi.csv)、[各来源三范围汇总](summary.csv)、[六来源均值](overall_summary.csv)、[逐图指标](per_image.csv)、[逐人体指标](per_person.csv)、[样本和 ROI 清单](sample_manifest.json)、[协议及模型哈希](protocol.json)、[验证记录](validation.json)。

复现使用已有项目内环境：`env CUDA_VISIBLE_DEVICES=7 experiments/analysis/psnr_ssim_five_20261018/.venv/bin/python -B experiments/analysis/p_series_advpatch_pnap_metrics_20261111/run_metrics.py --workers 8 --device cuda`。运行入口保护已完成结果，复算请使用独立输出目录。后处理入口为本目录的 `analyze.py`。
