已完成三个论文 PNG 补丁在完整 640×640 画布上的 PSNR/SSIM 计算。

使用 INRIA 全部 288 张测试图、589 个人体框。每个方法对应用户提供的一个 288×288 RGB PNG 补丁；先逐图计算完整画布分数，再对 288 张图等权平均。画布包含灰色 padding。

| 方法 / 文件 | PSNR ↑（dB） | SSIM ↑ |
|---|---:|---:|
| AdvPatch (paper raw.png) | 21.9525 | 0.961070 |
| P series (59_0.45.png) | 22.7138 | 0.961492 |
| P series (62_0.419.png) | 22.7659 | 0.961497 |

同一组输入在人体 ROI 与完整画布上的对照：

| 文件 | 人体 ROI PSNR | 人体 ROI SSIM | 完整画布 PSNR | 完整画布 SSIM |
|---|---:|---:|---:|---:|
| raw.png | 12.6681 | 0.686711 | 21.9525 | 0.961070 |
| 59_0.45.png | 13.4334 | 0.689476 | 22.7138 | 0.961492 |
| 62_0.419.png | 13.4842 | 0.689556 | 22.7659 | 0.961497 |

原图先以 RGB 127 灰色居中补成正方形，再用 PIL 双线性缩放到 640×640。补丁读取为 float32 RGB/255，从原始 288×288 直接双线性缩放至人体框 25% 面积的正方形，位于人体框中心，测试 EOT 关闭。

PSNR/SSIM 在精确 float32 渲染张量转 float64 后计算，RGB data_range=1。SSIM 为 11×11 高斯窗口、sigma=1.5、RGB 通道平均、总体协方差，边缘按 skimage 标准有效窗口规则处理。

所有 288 张干净图和 864 张贴图结果的张量哈希都与之前人体 ROI 评估一致；两次只改变指标计算区域。逐图结果、汇总和对照分别见 per_image.csv、summary.csv、roi_vs_full.csv。完整输入与版本信息见 protocol.json，验证见 validation.json。

P 系列保留文件名标识。本结果描述这些论文 PNG 在当前冻结协议下的表现，不恢复旧 Table 5 未记录的实验设置。

复现：在项目根目录运行 `experiments/analysis/psnr_ssim_five_20261018/.venv/bin/python -B experiments/analysis/paper_patch_full_canvas_metrics_20261111/run_full.py --workers 8`。脚本保护已有完整结果。
