# PAC-yolo Git 更改记录整理

整理日期：2026-12-21。范围为 `/datacc05/huotianlin/code-hu/PAC-yolo` 主仓库的全部现有提交，以及生成本报告前的工作区改动。时间统一使用北京时间（UTC+8）。

## 仓库状态

- 当前分支：`main`。
- 当前提交：`253825720cf983acebc28c2ada5c758363674f24`。
- `HEAD`、`main` 和本地远程跟踪引用 `origin/main` 指向同一提交；双方差异为 `0 / 0`。本次没有执行 fetch，远程服务器的实时状态未重新查询。
- 主仓库共有 **7 次提交**，作者均为 **Jinyu Hu**；没有标签，也没有其他本地分支。
- 首次提交：2026-10-22 10:31:29；最新提交：2026-12-18 08:50:00。
- 整理前暂存区为空。工作区有 **2 个已跟踪文件被修改**，以及 **6 个未跟踪目录、805 个未被忽略的未跟踪文件**。

这些记录体现三个阶段：初始源码快照导入、实验目录重组，以及检测评测与图像质量分析的分组归档。目录名中的日期是实验或产物日期，不等于 Git 提交日期。例如，多个 11 月和 12 月的实验结果集中在 12 月 18 日提交。

## 提交时间线

| 提交时间 | 提交 | 中文整理 | 涉及路径数 |
| --- | --- | --- | ---: |
| 2026-10-22 10:31:29 | `e162ce3` | 初始导入 PAC / YOLOv5 实验代码、协议与基线资料 | 5,371 |
| 2026-11-10 20:01:07 | `0cbd284` | 重组实验目录，将 PAC-P/R/T 与对应 AdvPatch 代码归入 ours | 12,641 |
| 2026-12-18 08:48:42 | `e584e56` | 清理实验缓存跟踪，完善忽略规则、CSV 属性与目录索引 | 27 |
| 2026-12-18 08:49:49 | `49b837e` | 新增干净检测器回放、det-mAP 评测与 PNAP 表格核验 | 71 |
| 2026-12-18 08:49:56 | `9371d91` | 新增补丁图像质量指标、论文对比与补丁可视化 | 374 |
| 2026-12-18 08:49:57 | `1afa5cf` | 新增图像质量文献来源与检索证据审计 | 30 |
| 2026-12-18 08:50:00 | `2538257` | 新增 DAP 论文方法实现与六检测器独立训练、评测 | 274 |

统计使用 `git diff-tree --root --no-commit-id --name-status --no-renames -r <commit>`。关闭重命名识别时，文件移动会计为旧路径删除和新路径新增，因此目录重组提交的路径数不能理解为新增功能数。

## 各次提交的实际内容

### e162ce3：初始代码与实验协议导入

原始标题：`Initial import: PAC YOLOv5 experiment code and protocols`。

- 导入多个 YOLOv5 实验源码树，包括早期 PAC、修正版、AdvPad、AdvReal 2D、CAP / RFA-Tex、AdvReal 换色、AdvPatch + CAP 和 T-SEA / NAP。
- 导入 AdvPatch / YOLOv2 作者参考代码、独立实验驱动脚本、实验协议和基线调研说明。
- 建立项目 README、许可证、第三方声明和 `.gitignore`，限定主仓库的归档范围。
- 所有 5,371 个路径均为新增。该提交是已有工作的集中快照，不能据此还原更早的逐日开发过程。

### 0cbd284：实验结构整理与 PAC-P/R/T 归类

原始标题：`Organize PAC experiments and group PAC-P/R/T under ours`。

- 将源码、实验记录和图片归入 `experiments/ours/`、`experiments/baselines/`、`experiments/NCQ/` 和 `experiments/analysis/`。
- 将 YOLOv5s AdvPatch 与共享代码的 PAC-P/R/T 归入 `experiments/ours/yolov5-advpad-20260908/`。
- 更新移动后的路径引用、依赖源码校验和和各类目录索引。
- 同时归档当时的 PNAP-YOLO、NCQ、随机色板、结构置换和 AdvPatch 核验记录。
- 关闭重命名识别后的统计：新增 7,271、修改 4、删除旧路径 5,366。

提交说明记录的当时验证包括：原有数值和模型哈希保留，21 个补丁运行、36 个张量哈希、61 个依赖源码哈希以及 216 格结果索引通过核验。本次整理读取这些历史验证记录，没有重新运行实验。

### e584e56：缓存清理与实验索引

原始标题：`Exclude generated experiment caches and update indexes`。

- 扩展 `.gitignore`，覆盖 runtime、cache、`.deps`、临时文件、NPY / NPZ、可再生成中间产物及下载的文献快照。
- 新增 `.gitattributes` 的 `*.csv -text`，保留 CSV 原始字节，避免自动文本转换破坏清单中的哈希。
- 更新根 README、实验总索引、analysis 和 baselines 索引。
- 移除 18 个已跟踪 runtime 文件；归档的历史整理报告说明当时只从索引移除，本地文件予以保留。
- 新增 `experiments/analysis/git_change_review_20261217/`，保存当时的分组和暂存清单。
- 统计：新增 4、修改 5、删除 18。

`git_change_review_20261217/report.md` 是 12 月 17 日的暂存状态快照，写有“暂不提交”。当前 Git 日志显示这五个功能组已在 12 月 18 日形成五次提交，应按当前日志理解现状。

### 49b837e：干净检测评测与 PNAP 表格核验

原始标题：`Add clean detector replay and PNAP table audits`。

- `experiments/analysis/clean_det_map_20261215/`：六检测器干净 det-mAP、真实 GT AP50、协议及核验记录。
- `experiments/analysis/clean_replay_20261215/`：冻结检测器和像素流程的干净推理回放。
- `experiments/analysis/pnap_table_rows_20261215/`：PNAP 结果导出、LaTeX 表格行、历史结果表的均值与下降值核验。
- 包含评测 / 导出 / 审计脚本、汇总结果和报告，71 个路径均为新增。

报告区分以检测器自身预测作参考的 det-mAP 与真实 GT AP50；表格核验还标出若干历史单元格冲突，便于回溯原始结果。

### 9371d91：补丁图像指标与视觉比较

原始标题：`Add patch image-quality metrics and visual comparisons`。

- 汇总 PSNR、SSIM、LPIPS，分别保留人体 ROI 和去 padding 的有效整图口径。
- 新增论文指定 PNG 的指标、各基线 PNG 对比、P 系列 / AdvPatch / PNAP 指标，以及论文结果比较。
- 新增补丁分辨率敏感性分析、整画布和人体 ROI 测量。
- 扩展 `experiments/analysis/pac_patch_visualizations_20260910/` 的 PNG、padding 比较、HTML 画廊与资源。
- 统计：新增 373、修改 1。较大体积主要来自结果 CSV 和完整图片资源。

主要入口：`article_png_metrics_20261216/report.md`、`article_png_baselines_20261216/comparison/report.md`、`p_series_advpatch_pnap_metrics_20261111/report.md`、`patch_resolution_sweep_20261111/report.md` 和补丁可视化 README。

### 1afa5cf：图像质量文献来源审计

原始标题：`Add image-quality literature source audit`。

- 全部新增内容位于 `experiments/analysis/literature_image_quality_20261216/`。
- 保留来源清单、CVF / arXiv / 出版商 / 搜索结果的证据 JSON。
- 新增 `audit_sources.py` 和 `summarize_search.py`，支持来源审计和搜索结果汇总。
- 30 个路径均为新增；下载全文快照按照前一维护提交的规则保留在本地并忽略。

### 2538257：DAP 方法实现与六检测器评测

原始标题：`Add DAP implementation and six-detector evaluations`。

- `experiments/baselines/dap_reproduction_20261217/`：按论文重写 DAP，包含补丁训练、检测器候选框处理、攻击评测、图像指标、来源证据、运行清单与补丁比较图。
- 六检测器为 YOLOv2、YOLOv3、YOLOv4、YOLOv5s、YOLOv5m 和 Faster R-CNN，归档各自训练源模型上的白盒评测。
- `experiments/analysis/dap_paper_patch_metrics_20261217/`：论文截图补丁提取、来源核验和图像指标。
- 274 个路径均为新增，其中基线实现目录 245 个、截图指标目录 29 个。

结果入口：`experiments/baselines/dap_reproduction_20261217/six_detectors_person_cosine_20261217/report.md`。报告明确这是项目选择参数后的论文实现版本，部分模型没有超过自然图对照，不能仅凭归档提交认定全部模型均成功复现作者结果。

## 当前未提交改动

以下为生成本报告前的状态，均未进入上述 7 次提交。

| 路径 | 状态 / 文件数 | 内容 |
| --- | --- | --- |
| `experiments/analysis/README.md` | 已跟踪，新增 2 行 | 新增 K-means 环境基色提取与 AdvPatch 换色评测索引 |
| `experiments/baselines/README.md` | 已跟踪，新增 2 行 | 新增 PNAP-DETR 白盒 / 黑盒实验索引 |
| `experiments/analysis/historical_methods_metrics_20261218/` | 未跟踪，7 文件 | 历史方法的六模型 mAP、ASR、人体 ROI 指标汇总，含 DAP 扩展报告 |
| `experiments/analysis/history_lookup_20261218/` | 未跟踪，7 文件 | PAC-P1/P2 历史对话定位与生成方法说明 |
| `experiments/analysis/kmeans_advpatch_metrics_20261218/` | 未跟踪，24 文件 | 环境基色换色后的六模型 mAP 与 PSNR / SSIM / LPIPS 成对评测 |
| `experiments/analysis/kmeans_base_colors_20261218/` | 未跟踪，584 文件 | K-means 基色提取脚本，支持整图、排除人体的背景和逐人体背景环带，含色板 / JSON / CSV |
| `experiments/analysis/pnap_detr_check_20261218/` | 未跟踪，7 文件 | PNAP-DETR 文献检索、出版商访问与来源检查记录 |
| `experiments/baselines/pnap_detr_20261218/` | 未跟踪，176 文件 | PNAP 的 DETR 适配、10 轮重放、500 轮训练结果、白盒 / 黑盒 / 迁移评测和审计 |

工作区 README 和报告说明 PNAP-DETR 的 500 轮训练与最终评测已完成。这个结论来自现有实验报告；Git 状态只能证明这些产物尚未提交。

生成本报告会新增 `experiments/analysis/git_history_20261221/report.md`，它不计入上表的整理前统计。

## 核验依据

本次读取并交叉核对了 `git log --all`、`git branch -avv`、各提交的消息和文件清单、`git diff`、`git diff --cached`、`git ls-files --others --exclude-standard`、分支差异计数和相关实验报告。未执行训练或模型评测，也未创建提交或推送。

查询具体提交的完整差异可使用：

```bash
git show --stat 2538257
git show 2538257 -- experiments/baselines/dap_reproduction_20261217/
git log --reverse --date=iso --format='%h %ad %s'
git status --short --branch
```
