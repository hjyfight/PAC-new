已完成用户指定补丁 PNG 的六来源 PSNR、SSIM、LPIPS 全量评测。

日期：2026-12-16。YOLOv5s 的 AdvPatch 使用 article/images/main/raw.png，PAC-P1 使用 59_0.45.png，PAC-P2 使用 62_0.419.png。P1/P2 按用户给出的顺序对应。

其余五个训练来源使用各自生成的 best 补丁对应 PNG（15 张已逐像素验证为原浮点补丁的截断 8-bit 导出）。全部 18 张 PNG 以 RGB uint8 解码后除以 255，保持原生尺寸；由冻结贴图器直接双线性缩放到人体框对应贴片大小，没有提前缩放到 300×300。三个指定 PNG 原生为 288×288，其余生成 PNG 为 300×300。

每个补丁覆盖 INRIA Test 全部 288 张图、589 个人体，累计 5184 个图像—补丁对。未重新训练，也未计算新补丁的攻击 AP/ASR。

人体 ROI，六个训练来源等权平均：

| 方法 | PSNR ↑（dB） | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|
| AdvPatch | 14.4941 | 0.707164 | 0.326029 |
| PAC-P1 | 15.0089 | 0.712163 | 0.305877 |
| PAC-P2 | 14.9951 | 0.710393 | 0.296897 |

去掉人工 padding 的有效整图，六来源等权平均：

| 方法 | PSNR ↑（dB） | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|
| AdvPatch | 22.5128 | 0.951910 | 0.060638 |
| PAC-P1 | 23.0183 | 0.952815 | 0.055949 |
| PAC-P2 | 23.0008 | 0.952485 | 0.054879 |

YOLOv5s 单独结果，人体 ROI：

| 方法 | PSNR ↑（dB） | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|
| AdvPatch | 12.6681 | 0.686711 | 0.382249 |
| PAC-P1 | 13.4334 | 0.689476 | 0.360129 |
| PAC-P2 | 13.4842 | 0.689556 | 0.357791 |

YOLOv5s 单独结果，去 padding 的有效整图：

| 方法 | PSNR ↑（dB） | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|
| AdvPatch | 20.7164 | 0.948139 | 0.074822 |
| PAC-P1 | 21.4777 | 0.948700 | 0.068848 |
| PAC-P2 | 21.5298 | 0.948707 | 0.068310 |

参考是同一张干净图；PIL RGB 原尺寸居中填充 RGB(127,127,127) 正方形后，双线性缩放到 640×640。每个 GT 人体框中心放置方形补丁，边长 round(sqrt(0.25×框宽×框高))，测试 EOT 关闭。支持区域外保持完全一致。

人体 ROI 是全部 GT 人体框，floor/ceil 坐标并裁到图像边界，宽高至少 11 像素；589 个全部有效。各图先平均所有 ROI，再平均 288 张图，最后六个固定训练来源等权平均。这六个来源不是六个随机训练种子。

PSNR：RGB [0,1]，data_range=1，MSE 转 float64；SSIM：11×11 高斯窗口，σ=1.5，K1=0.01，K2=0.03，RGB 通道平均，总体协方差。LPIPS：官方 AlexNet/v0.1，lpips==0.1.4，输入映射并截断到 [-1,1]，ROI 双三次缩放 224×224、align_corners=False；有效整图不额外缩放。计算输入为贴图后 float32 张量，不包含检测框、文字或展示拼图。

[patch_images.csv](patch_images.csv) 记录全部实际 PNG 的绝对路径与 SHA256；[summary.csv](summary.csv) 提供各来源结果；[overall_summary.csv](overall_summary.csv) 提供六来源均值；[per_image.csv](per_image.csv)、[per_person.csv](per_person.csv) 为逐图和逐人体指标；[protocol.json](protocol.json) 保存完整参数与模型哈希。

example_images/<source>/ 保存固定样本 person_and_bike_095.png 的干净图、贴图、去 padding 图和 ROI；exact_metric_inputs.npz 保存精确 float32 计算输入，PNG 是 8-bit 展示版本。

[comparison_previous.csv](comparison_previous.csv) 仅记录与 2026-11-11 浮点补丁实验的数值变化；本次既更换了 YOLOv5s 的三张补丁，也统一采用 PNG 输入，因此变化不能只归因于算法。所有样本/标签、补丁图片哈希、支持区域外不变和逐人体→逐图→逐来源→六来源平均均已核对。

这些分数描述与干净图的相似程度，可作为隐蔽性的辅助量；本次没有人评、背景适配实验或新补丁攻击效果评测。
