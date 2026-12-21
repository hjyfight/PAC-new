# K-means 环境基色应用到 AdvPatch 的评测

日期：2026-12-18。INRIA 验证集 288 张图、589 个人体，六个模型分别复用各自原始 AdvPatch 的 best 浮点补丁；每个人体使用对应背景环带提取的三种基色。没有重新训练。

换色沿用 PAC-P：令 x 为 [0,1] 的源 RGB 像素、C 为 [0,255] 的三基色矩阵，y = clamp(x @ (C/255), 0, 1)；RGB 权重不作和为 1 的归一化。三种基色按环境像素占比排序，逐目标换色。所有人体同时贴补丁，因此这是使用 GT 框的逐人体自适应换色评测。

人体 ROI 的三项隐蔽性指标，先平均每图内人体，再对 288 图平均：

| 模型 | 方法 | mAP50 ↓（%） | PSNR ↑（dB） | SSIM ↑ | LPIPS ↓ |
|---|---|---:|---:|---:|---:|
| yolov2 | AdvPatch | 12.5121 | 13.8531 | 0.700175 | 0.357774 |
| yolov2 | K-means 换色 | 84.3602 | 12.4957 | 0.699413 | 0.296874 |
| yolov3 | AdvPatch | 19.0938 | 15.4002 | 0.713697 | 0.305288 |
| yolov3 | K-means 换色 | 49.5877 | 13.0758 | 0.707204 | 0.280537 |
| yolov4 | AdvPatch | 14.5676 | 14.7995 | 0.713977 | 0.304861 |
| yolov4 | K-means 换色 | 21.0602 | 12.3068 | 0.709431 | 0.285503 |
| yolov5s | AdvPatch | 30.3580 | 15.0119 | 0.716033 | 0.302072 |
| yolov5s | K-means 换色 | 50.7003 | 12.9484 | 0.711132 | 0.267790 |
| yolov5m | AdvPatch | 21.5844 | 15.1055 | 0.709285 | 0.304548 |
| yolov5m | K-means 换色 | 28.5942 | 13.1620 | 0.704870 | 0.281568 |
| fasterrcnn | AdvPatch | 17.8480 | 15.0073 | 0.718796 | 0.301968 |
| fasterrcnn | K-means 换色 | 50.6400 | 12.7629 | 0.711331 | 0.280606 |
| 六模型均值 | AdvPatch | 19.3273 | 14.8629 | 0.711994 | 0.312752 |
| 六模型均值 | K-means 换色 | 47.4904 | 12.7919 | 0.707230 | 0.282146 |

六模型平均 mAP50 上升 28.1631 个百分点，攻击效果下降。人体 ROI 的 PSNR 下降 2.0710 dB、SSIM 下降 0.004764，LPIPS 下降 0.030606。三项图像指标中只有 LPIPS 改善。

去 padding 的有效整图，六模型均值：

| 方法 | PSNR ↑（dB） | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|
| AdvPatch | 22.8746 | 0.952798 | 0.057220 |
| K-means 换色 | 20.6940 | 0.951933 | 0.051641 |

RGB 分量截断比例与纯白像素比例（在原生 300×300 换色补丁上，589 个目标等权）：

| 模型 | 分量截断比例 | 纯白像素比例 |
|---|---:|---:|
| yolov2 | 11.37% | 8.53% |
| yolov3 | 5.68% | 3.74% |
| yolov4 | 10.16% | 7.04% |
| yolov5s | 8.46% | 6.02% |
| yolov5m | 7.47% | 5.35% |
| fasterrcnn | 8.61% | 6.15% |

图片预处理为原尺寸 RGB 图居中填充 RGB(127,127,127) 正方形，再 PIL 双线性缩放 640×640。补丁贴在 GT 框中心，面积为人体框的 25%，使用已有贴图器的整数取整及边界裁剪，测试 EOT 关闭。

mAP50 与 mAP50:95 使用现有六检测器和 YOLOv5 AP 实现，conf=0.001、NMS IoU=0.6、max_det=300。干净图和原始 AdvPatch 都重新评估。本次检测器使用与三指标完全相同的 CPU 贴图张量，原始 AdvPatch 与历史 mAP50 最大差 0.044832 个百分点。YOLOv5s 插值对照为 CPU=30.357994%、GPU=30.366912%、历史=30.402826%；插值只解释部分差异，其余运行数值差异未逐项拆分。表格统一使用本次成对重评值，详见 renderer_comparison.json。

PSNR/SSIM 在实际贴图后的 float32 RGB 张量上转 float64 计算，SSIM 为 11×11 高斯窗口、sigma=1.5、总体协方差、RGB 通道平均。LPIPS 使用官方 AlexNet v0.1，输入映射到 [-1,1]，人体 ROI 双三次缩放到 224×224。原始 AdvPatch 的 PSNR、SSIM 和人体 ROI LPIPS 与历史浮点补丁评测一致；有效整图 LPIPS 的批量计算最大差 <2e-6。

本次使用原始浮点 AdvPatch，不是 article/images/main/raw.png 的截图版；与早先指定 PNG 的评测数据需区分。指标参考均为同一张干净图，描述该协议下的图像相似性。

输出：map.csv（含 mAP50:95）、summary.csv、overall_summary.csv、per_image.csv、per_person.csv、paired_differences.csv、clipping.csv、recolored_patches.csv 和 validation.json。per_source/<模型>/protocol.json 保存完整协议和哈希；example_images 保存原图、贴图、ROI、原生换色补丁及精确 float32 NPZ。

[YOLOv5s 干净图、AdvPatch、换色后对照](comparison_yolov5s.png)。

在本目录运行，使用 PAC 环境解释器 `/datacc05/huotianlin/miniconda3/envs/pac/bin/python`。scikit-image 0.24.0 及配套依赖位于本任务 `.deps`，LPIPS 0.1.4 与离线权重复用已有评测。

复现单模型：

```bash
python run_experiment.py --detector yolov5s --device cuda:6 --workers 4 --batch-size 8
```

六模型完成后运行 `python summarize.py`。已完成目录会保留，不会被运行脚本覆盖。
