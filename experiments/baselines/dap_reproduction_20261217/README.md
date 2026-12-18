六检测器独立训练与评估已完成，结果见 six_detectors_person_cosine_20261217/report.md，数值见 summary.csv，补丁图见 patches_comparison.png。五个新增模型各训练200轮，YOLOv2复用已完成的同方法版本。

DAP 的单模型论文方法复现难度中等。它直接优化 RGB 补丁，不训练 GAN；现有 YOLOv2 权重、INRIA 614 张训练图、288 张测试图和空闲 RTX 4090 可复用。

截至 2026-12-17，未找到 CVPR 2024《DAP: A Dynamic Adversarial Patch for Evading Person Detectors》的作者公开实现。正式正文、补充材料和 arXiv 页面未给出代码链接。GitHub 精确标题搜索、README 搜索和 arXiv ID 搜索未定位作者代码；找到的 waseda-zzh/DAP 对应另一篇视觉定位论文。本次用户已选择按论文重写，先使用本地 YOLOv2 权重。

公开来源和查询结果保存在 evidence/。正文来源与论文截图评测保留在 ../../analysis/dap_paper_patch_metrics_20261217/，本次任务没有改写那份报告。

实现保留论文三项损失（检测损失、负平方余弦相似度、TV）、权重 1/4/0.5、Adam lr=0.001、416×416 训练输入和 EOT/CT。作者原始自然参考图、训练轮数、batch size、补丁纹理尺寸、TV 的归一化和 CT 向量长度/数量未取得；本次选择会写入每次运行的 manifest.json，不能宣称精确重现作者数字。

本次配置：YOLOv2；200 epochs；batch size 16；seed=0；300×300 自由 RGB 补丁；每个人框中心面积比例 0.25；本地 Darknet 自然狗照片的中心方形裁剪作为参考图；CT 每次两条褶皱、接近垂直 ±5°、位移长度为边长 5%～15%；0.7 解释为透视失真幅度；TV 按内部 RGB 像素位置平均。这些参数明确属于本次实现选择。

从项目根目录运行：

```bash
/datacc05/huotianlin/miniconda3/envs/pac/bin/python -B experiments/baselines/dap_reproduction_20261217/run_experiment.py --device cuda:2 --epochs 200 --batch-size 16 --workers 4
```

运行流程先执行两个完整梯度步骤，验证 YOLOv2 权重冻结、检测损失通过 EOT/CT 对补丁产生非零梯度；通过后训练全部 614 图；按每轮训练总损失选 best.png；最后计算完整 288 图、589 人体的 PSNR、SSIM、LPIPS。

评测沿用既有冻结协议：RGB127 居中补成方形、PIL 双线性缩放 640×640、补丁面积比例 0.25、测试 EOT 关闭；人体 ROI 在图内等权平均，再对图片等权平均；同时报告去除 padding 的有效整图。LPIPS 使用官方 AlexNet v0.1，人体 ROI 双三次缩放 224×224。使用相同 RGB PNG 贴图后 float32 输入，PSNR/SSIM 转 float64；补丁支持区域外要求严格一致。

evaluate_patch.py 需要实际 PNG 和 provenance.json；来源记录区分 author_original、paper_implementation、pipeline_validation。真实训练结果尚未生成时，不会把截图控制或单样本核验写成完整复现成绩。

当前验证：三个脚本均通过 Python 语法检查；新指标入口已在 person_and_bike_095.png 上执行，两个区域的 PSNR、SSIM、LPIPS 及干净/攻击输入 SHA256 均与原已审计结果完全一致。记录位于 pipeline_validation/comparison_validation.json。本控制使用论文截图，只验证评测入口。

当前训练状态：200 轮训练和全部 288 图指标评测已完成；结果见 report.md。

这些图像指标不等同于人眼隐蔽性；若用于论文对比，还应配对报告攻击 AP/ASR，并通过人评判断自然程度与显眼程度。
