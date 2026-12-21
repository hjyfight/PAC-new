# K-means 环境基色提取

`extract_base_colors.py` 从 RGB 原图提取基色，默认 K=3、seed=0，不缩放、不添加 padding。使用 sklearn KMeans（k-means++、n_init=10），最多均匀抽取 50,000 个像素拟合；全部选中像素用于统计占比。按占比从大到小排序，RGB 值打破平局。

在 PAC-yolo 项目根目录运行。现有解释器为 `/datacc05/huotianlin/miniconda3/envs/pac/bin/python`；依赖 NumPy、Pillow、scikit-learn、threadpoolctl。

单张环境图：

```bash
python experiments/analysis/kmeans_base_colors_20261218/extract_base_colors.py --images /path/to/environment.jpg --k 3 --seed 0 --output experiments/analysis/kmeans_base_colors_20261218/outputs/environment
```

INRIA 验证集逐人体背景环带：

```bash
python experiments/analysis/kmeans_base_colors_20261218/extract_base_colors.py --images experiments/ours/yolov5-master/datasets/inria/images/val --labels experiments/ours/yolov5-master/datasets/inria/labels/val --region ring --ring-scale 2 --k 3 --seed 0 --output experiments/analysis/kmeans_base_colors_20261218/outputs/inria_val
```

`--region image` 使用整图；`background` 排除所有行人 GT 框后每图提取一套；`ring` 将每个人框宽高以中心扩大到 2 倍，再排除所有行人框，每个人提取一套。标签是 YOLO 归一化 `class cx cy w h`，默认 person class=0。单图传标签文件，目录传保持相同子目录结构的标签目录。

空环带回退到全图无行人的背景，保存 `fallback_reason`；完全没有背景像素时明确报错。样本颜色不足 K 种时复制主色补齐 K×3，补齐项占比为零，`effective_k` 记录实际聚类数。

输出为每图 JSON、色板 PNG、汇总 `base_colors.csv` 和协议 `manifest.json`。JSON 的 `palettes` 保存目标索引、原图 xyxy 框、浮点 RGB 中心 `base_colors_rgb`、展示用整数 RGB、HEX、像素数、占比、抽样像素数、随机种子及提色耗时。输入图、标签和脚本保存 SHA-256。同一输入、参数和依赖版本可复现基色，耗时随硬件变化。

可直接导入：

```python
import sys
import numpy as np
from PIL import Image

sys.path.insert(0, "experiments/analysis/kmeans_base_colors_20261218")
from extract_base_colors import extract_base_colors

image = np.asarray(Image.open("environment.jpg").convert("RGB"))
result = extract_base_colors(image, k=3, seed=0)
base_colors = np.asarray(result["base_colors_rgb"], dtype=np.float32)  # (3, 3), RGB 0..255
```

该矩阵可传给已有 `utils.patch.recolor(patch, base_colors)` 或 `ColorProbPatch(base_colors)`。本任务只提取基色，现有 PAC-P 换色公式不变；真实环境基色可能使现有换色结果截断，攻击和隐蔽性需另行评测。

实际验证：INRIA 288 张图、589 个人体全部成功，得到 589 套三色基色，没有空环带回退；CSV 共 1767 行。RGB 范围、占比、计数和全部色板 PNG 完整性通过检查。合成输入验证通过：精确中心与占比、固定种子抽样复现、纯色图、排除全部行人、空环带回退及无背景拒绝。
