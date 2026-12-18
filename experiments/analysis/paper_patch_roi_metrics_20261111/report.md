已完成论文 PNG 补丁的人体 ROI PSNR/SSIM 计算。

INRIA Test288（本地目录名 val），589 个人体框，全部有效。每张图内平均所有人体 ROI，再对 288 张图等权平均。每个方法只使用用户提供的一个补丁，不做六来源平均。

| 方法 / 文件 | PSNR ↑（dB） | SSIM ↑ |
|---|---:|---:|
| AdvPatch (paper raw.png) | 12.6681 | 0.686711 |
| P series (59_0.45.png) | 13.4334 | 0.689476 |
| P series (62_0.419.png) | 13.4842 | 0.689556 |

原始补丁均为 288×288 RGB PNG。以 PNG 像素 /255 读取，不预缩放为 300×300；冻结贴图器直接双线性缩放到各人框的贴图大小。位置为每个人框中心，面积为人框面积的 25%，测试 EOT 关闭。

先将干净图灰色补齐正方形并缩放到 640×640 以保持已有贴图协议，然后仅在对应 GT 人体 ROI 上计算指标；不是对完整画布、纯补丁纹理或任意背景进行比较。PSNR/SSIM 使用精确 float32 渲染张量转 float64，data_range=1。SSIM 为 11×11 高斯窗口、sigma=1.5、RGB 通道平均、总体协方差。

P 系列用文件名区分；用户尚未逐一确认 P1/P2 对应关系。本结果只描述所提供的 PNG 在当前统一协议下的表现，不构成旧 Table 5 的同条件复算。

逐图结果见 per_image.csv，逐人体见 per_person.csv，方法均值见 summary.csv。paired_differences.csv 为相对 raw.png 的逐图配对差及图片 bootstrap 95% 区间（2000 次，seed=20261111），不包含训练随机性或场景聚类。原文件哈希、实现版本及参数见 protocol.json，检查结果见 validation.json。

复现：从项目根目录运行 `experiments/analysis/psnr_ssim_five_20261018/.venv/bin/python -B experiments/analysis/paper_patch_roi_metrics_20261111/run_roi.py --workers 8`。脚本保护已有完整结果。
