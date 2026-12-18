# 含 padding / 去 padding 的场景对照

`index.html` 可离线打开，切换六个训练来源、五张固定示例和两种整图范围。每个示例包含 Clean、AdvPatch、PAC-P1、PAC-P2、PNAP-YOLO，点击图片可查看或保存原尺寸 PNG。

- `with_padding_yolov5s.png`：YOLOv5s 来源的五张示例，含灰色 padding。
- `without_padding_yolov5s.png`：相同五图去 padding 的版本。
- `paired_yolov5s_s01.png`：第一张示例的上下对照，两行显示比例相同。
- `images/`：250 张原尺寸 PNG。含 padding 为 640×640；去 padding 直接按 `content_xyxy` 裁剪，本页五图均为 640×480。

使用 2026-11-11 全量评估的同一组 24 个补丁。五张示例沿用 2026-10-18 随机种子 20261018 的固定抽样，不按指标或外观重新选图。精确 clean/targets 从已冻结的五图张量读取；所有 120 个新渲染结果逐一与全量评估保存的浮点张量 SHA256 对照。网页数字直接读取全量评估的逐图 CSV，不重新计算指标。

PNG 按 `round(clip(RGB, 0, 1) × 255)` 导出，不调亮、不归一化、不改变补丁。去 padding 的 PNG 与含 padding 图的对应像素完全一致。总览中的图片统一缩至 50% 供浏览，原尺寸单图不缩放。

复现（已有完整结果受到保护）：从项目根目录运行

```bash
experiments/analysis/psnr_ssim_five_20261018/.venv/bin/python -B experiments/analysis/pac_patch_visualizations_20260910/padding_comparison_20261113/render.py
```

全量指标见 `../../p_series_advpatch_pnap_metrics_20261111/report.md`；本页示例分数不能替代 288 张图的全量均值。
