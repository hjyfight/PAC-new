# 外观评估与分析

- [appearance_protocol_20261018](appearance_protocol_20261018/)：单对图像测量协议。
- [psnr_ssim_five_20261018](psnr_ssim_five_20261018/report.md)：五图 PSNR / SSIM / LPIPS 分析。
- [pac_patch_visualizations_20260910](pac_patch_visualizations_20260910/)：补丁 PNG、比较图与 HTML 画廊，已实际移入本目录。
- [kmeans_base_colors_20261218](kmeans_base_colors_20261218/README.md)：真实环境 K-means 基色提取，支持整图、背景及逐人体背景环带。
- [kmeans_advpatch_metrics_20261218](kmeans_advpatch_metrics_20261218/report.md)：环境基色应用到 AdvPatch，六模型 mAP 与 PSNR、SSIM、LPIPS 成对评测。

## 检测基线与表格核验

- [clean_det_map_20261215](clean_det_map_20261215/)：六个检测器的干净图 mAP 与协议核验。
- [clean_replay_20261215](clean_replay_20261215/)：固定检测器与像素流程的干净评估回放。
- [pnap_table_rows_20261215](pnap_table_rows_20261215/)：PNAP 结果表格、LaTeX 行和完整性审计。

## 图像指标与论文对比

- [article_png_metrics_20261216](article_png_metrics_20261216/)：论文 PNG 输入的统一图像指标。
- [article_png_baselines_20261216](article_png_baselines_20261216/)：各基线补丁 PNG 指标与比较结果。
- [p_series_advpatch_pnap_metrics_20261111](p_series_advpatch_pnap_metrics_20261111/)：P 系列、AdvPatch 与 PNAP 的图像指标。
- [paper_patch_full_canvas_metrics_20261111](paper_patch_full_canvas_metrics_20261111/)：整画布指标。
- [paper_patch_roi_metrics_20261111](paper_patch_roi_metrics_20261111/)：人体 ROI 指标。
- [patch_resolution_sweep_20261111](patch_resolution_sweep_20261111/)：补丁分辨率与输入协议敏感性分析。
- [paper_results_comparison_20261110](paper_results_comparison_20261110/)：论文结果对比与隐蔽性实验计划。

## DAP 与文献来源

- [dap_paper_patch_metrics_20261217](dap_paper_patch_metrics_20261217/report.md)：DAP 正式论文截图补丁的指标，含裁剪与来源核验。
- [DAP 六检测器复现实验](../baselines/dap_reproduction_20261217/six_detectors_person_cosine_20261217/report.md)：独立训练、mAP/ASR、图像指标与补丁图。
- [literature_image_quality_20261216](literature_image_quality_20261216/)：图像质量文献检索、来源清单与审计脚本。
