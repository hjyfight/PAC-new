from pathlib import Path
import csv
import json
import math
import re
from statistics import mean

OUT = Path(__file__).resolve().parent
PROJECT = OUT.parents[2]
ROOT = PROJECT / 'experiments/baselines/pnap_yolo_20261102'
MODELS = ['yolov2', 'yolov3', 'yolov4', 'yolov5s', 'yolov5m', 'fasterrcnn']
LABELS = ['Yolov2', 'Yolov3', 'Yolov4', 'Yolov5s', 'Yolov5m', 'Faster R-CNN']
rows = list(csv.DictReader((ROOT / 'reports/20261108_141900/completed_metrics.csv').open()))
assert len(rows) == 72
audit = json.loads((ROOT / 'reports/20261108_141900/audit.json').read_text())
assert audit['passed'] and audit['formal_results_complete']
protocol = dict(images=288, targets=589, imgsz=640, patch_size=300,
                patch_area_fraction=0.25, eot=False, conf_thres=0.001,
                nms_iou=0.6, max_det=300, batch_size=8, preprocess='advpatch')
clean_values = {}
clean_paths = set()
for row in rows:
    metric_path = Path(row['metrics_file'])
    metric = json.loads(metric_path.read_text())
    clean_path = ROOT / 'sources' / row['source'] / 'eval' / row['target'] / 'clean/metrics.json'
    clean_paths.add(str(clean_path))
    clean_metric = json.loads(clean_path.read_text())
    assert metric['optimization_source'] == row['source']
    assert metric['detector'] == row['target']
    expected_relation = 'whitebox' if row['source'] == row['target'] else 'blackbox'
    assert row['relation'] == expected_relation
    assert metric['relation'] == ('whitebox' if expected_relation == 'whitebox' else 'blackbox_transfer')
    assert metric['patch_id'] == 'pnap_' + row['checkpoint']
    assert metric['patch_sha256'] == row['patch_sha256']
    assert math.isclose(metric['map50_pct'], float(row['map50_pct']), abs_tol=1e-10)
    assert math.isclose(clean_metric['map50_pct'], float(row['clean_map50_pct']), abs_tol=1e-10)
    assert metric['weights_sha256'] == clean_metric['weights_sha256']
    for key, value in protocol.items():
        assert metric[key] == value, (metric_path, key)
        assert clean_metric[key] == value, (clean_path, key)
    target = row['target']
    if target in clean_values:
        assert clean_values[target] == clean_metric['map50_pct']
    clean_values[target] = clean_metric['map50_pct']
clean = [clean_values[m] for m in MODELS]
clean_mean = mean(clean)
selections = {}
summary = []
cells = []
for selection in ['best', 'final']:
    selected = {(r['source'], r['target']): r for r in rows if r['checkpoint'] == selection}
    assert len(selected) == 36
    wb = [float(selected[m, m]['map50_pct']) for m in MODELS]
    bb = [float(selected[s, t]['map50_pct']) for s in MODELS for t in MODELS if s != t]
    assert len(wb) == 6 and len(bb) == 30
    data = dict(selected=selected, wb=wb, wb_mean=mean(wb), bb_mean=mean(bb), all_mean=mean(wb + bb))
    selections[selection] = data
    summary.append(dict(selection=selection, source='ALL', whitebox_map50_pct=mean(wb),
                        blackbox_map50_pct=mean(bb), six_target_map50_pct=mean(wb + bb)))
    for source in MODELS:
        assert len({selected[source, t]['patch_sha256'] for t in MODELS}) == 1
        values = [float(selected[source, t]['map50_pct']) for t in MODELS]
        five = [v for t, v in zip(MODELS, values) if source != t]
        summary.append(dict(selection=selection, source=source,
                            whitebox_map50_pct=float(selected[source, source]['map50_pct']),
                            blackbox_map50_pct=mean(five), six_target_map50_pct=mean(values)))
        for target, value in zip(MODELS, values):
            row = selected[source, target]
            cells.append(dict(selection=selection, source=source, target=target,
                              relation=row['relation'], map50_pct=value,
                              clean_map50_pct=clean_values[target],
                              absolute_drop_pp=clean_values[target] - value,
                              checkpoint_epoch=row['checkpoint_epoch'], metrics_file=row['metrics_file']))
main = list(csv.DictReader((ROOT / 'tables/comparison_best_with_pnap.csv').open()))
main_pnap = next(r for r in main if r['method'] == 'PNAP-YOLO')
assert math.isclose(selections['best']['wb_mean'], float(main_pnap['wb_map50']), abs_tol=1e-10)
assert math.isclose(selections['best']['bb_mean'], float(main_pnap['bb_map50']), abs_tol=1e-10)


def cell(value, drop):
    return f'{value:.2f}' + r'$^{(' + f'{drop:.2f}' + r'\downarrow)}$'


def whitebox_row(selection):
    data = selections[selection]
    values = [cell(v, c - v) for c, v in zip(clean, data['wb'])]
    values.append(cell(data['wb_mean'], clean_mean - data['wb_mean']))
    return 'PNAP-YOLO & ' + ' & '.join(values) + r' \\'


def transfer_rows(selection, insert=False):
    selected = selections[selection]['selected']
    lines = []
    for source, label in zip(MODELS, LABELS):
        values = [float(selected[source, t]['map50_pct']) for t in MODELS]
        avg = mean(values)
        formatted = [cell(v, c - v) for c, v in zip(clean, values)]
        formatted.append(cell(avg, clean_mean - avg))
        if insert:
            lines.append('% ' + label + ' source; insert within its multirow group.')
        lines.append(('~' if insert else label) + ' & PNAP-YOLO & ' + ' & '.join(formatted) + r' \\')
    return '\n'.join(lines)


for selection in ['best', 'final']:
    header = ('% PNAP-YOLO ' + selection + '; current PAC evaluation protocol.\n'
              '% Superscripts: current clean minus attack mAP50, in percentage points.\n'
              '% Historical rows with different clean baselines are not matched comparisons.\n')
    (OUT / f'whitebox_{selection}_row.tex').write_text(header + whitebox_row(selection) + '\n')
    (OUT / f'blackbox_{selection}_rows.tex').write_text(
        header + '% Avg. includes all six target models, including the white-box diagonal.\n'
        '% Add one PNAP row per source group and change multirow{5} to multirow{6}.\n'
        + transfer_rows(selection, insert=True) + '\n')

clean_row = 'Clean & ' + ' & '.join(f'{v:.2f}' for v in clean + [clean_mean]) + r' \\'
wb_table = r'''\begin{table*}[t]
  \centering
  \renewcommand{\arraystretch}{1.2}
  \caption{White-box Attack Performance ($mAP_{50}$, \%) of PNAP-YOLO on INRIA (Lower is Better). Patches are selected by minimum training loss after 500 training epochs. Superscripts denote absolute decreases from the corresponding clean baseline in percentage points.}
  \label{tab:pnap_whitebox}
  \resizebox{1.0\textwidth}{!}{%
    \begin{tabular}{l ccccccc}
      \toprule
      Method & Yolov2 & Yolov3 & Yolov4 & Yolov5s & Yolov5m & Faster R-CNN & Avg.\\
      \midrule
''' + '      ' + clean_row + '\n      ' + whitebox_row('best') + '\n' + r'''      \bottomrule
    \end{tabular}%
  }
\end{table*}
'''
(OUT / 'whitebox_pnap_table.tex').write_text(wb_table)
transfer_table = r'''\begin{table*}[t]
  \centering
  \renewcommand{\arraystretch}{1.2}
  \caption{Cross-model Attack Performance ($mAP_{50}$, \%) of PNAP-YOLO on INRIA (Lower is Better). The first column indicates the substitute model used to generate the patch. Diagonal entries are white-box results; off-diagonal entries are black-box results. Avg. includes all six target models. Superscripts denote absolute decreases from each target model's clean baseline in percentage points.}
  \label{tab:pnap_transfer}
  \resizebox{1.0\textwidth}{!}{%
    \begin{tabular}{l l ccccccc}
      \toprule
      Model & Method & Yolov2 & Yolov3 & Yolov4 & Yolov5s & Yolov5m & Faster R-CNN & Avg.\\
      \midrule
''' + transfer_rows('best') + '\n' + r'''      \bottomrule
    \end{tabular}%
  }
\end{table*}
'''
(OUT / 'transfer_pnap_table.tex').write_text(transfer_table)
for filename, data in [('cells.csv', cells), ('summary.csv', summary)]:
    with (OUT / filename).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)

report = '''# PNAP-YOLO 白盒与黑盒实验结果

正式主表采用 **best**：六个源模型均完成 500 轮训练后，按最低轮均训练总损失选择补丁。final 固定取第 500 轮，单独导出用于附录，不按测试分数在两套权重间选择。

指标为 person AP50（论文记为 mAP50），单位 %、越低越好。INRIA Test288/589 GT，输入 640，batch=8，补丁 300×300，人体框中心贴图、面积比例 25%，无测试 EOT。

可粘贴的文件：`whitebox_best_row.tex` 与 `blackbox_best_rows.tex`。黑盒片段按注释插入六个源分组，每组新增一行后将 `\\multirow{5}` 改为 `\\multirow{6}`。完整独立表格为 `whitebox_pnap_table.tex` 与 `transfer_pnap_table.tex`，需要 booktabs 和 graphicx。另有 final 片段供附录使用。

**评测一致性限制：你提供的旧白盒表推算的 Clean 为 76.71 / 95.90 / 92.42 / 95.10 / 95.30 / 81.39，均值 89.47。当前 PNAP 的 Clean 不同，因此新旧行不能当作同一评测下的公平比较，不能用旧 Clean 计算新 PNAP 的下降上标。** 用于论文横向比较时应统一更新同协议下的其他方法及 Clean；若保留历史结果，应明确分组并标明协议差异。未找到在上述旧 Clean 基准下评测的 PNAP 结果。

上标为对应当前 Clean 减去攻击后 mAP50 的绝对下降值，单位百分点，非相对降幅、非 ASR。减法和平均先使用完整精度，再统一保留两位小数；显示值相减可能与上标相差 0.01。

| 方法 | Yolov2 | Yolov3 | Yolov4 | Yolov5s | Yolov5m | Faster R-CNN | Avg. |
|---|---:|---:|---:|---:|---:|---:|---:|
'''
report += '| Clean | ' + ' | '.join(f'{v:.2f}' for v in clean + [clean_mean]) + ' |\n'
report += '| PNAP-YOLO best | ' + ' | '.join(f'{v:.2f}' for v in selections['best']['wb'] + [selections['best']['wb_mean']]) + ' |\n'
report += '''
| 训练源 | Yolov2 | Yolov3 | Yolov4 | Yolov5s | Yolov5m | Faster R-CNN | 六列 Avg. | 纯黑盒五目标 Avg. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
'''
selected = selections['best']['selected']
for source, label in zip(MODELS, LABELS):
    values = [float(selected[source, t]['map50_pct']) for t in MODELS]
    five = [v for t, v in zip(MODELS, values) if source != t]
    report += '| ' + label + ' | ' + ' | '.join(f'{v:.2f}' for v in values + [mean(values), mean(five)]) + ' |\n'
report += '''
原黑盒表每行 Avg. 包含白盒对角单元，导出片段保留六列平均。纯黑盒平均仅含另外五个目标，六源合计 30 个非对角单元；这两种均值不能混称。

| 权重 | 白盒六单元均值 | 纯黑盒三十单元均值 | 全三十六单元均值 |
|---|---:|---:|---:|
'''
for selection, data in selections.items():
    report += f"| {selection} | {data['wb_mean']:.2f} | {data['bb_mean']:.2f} | {data['all_mean']:.2f} |\n"
report += '''
旧 caption 的“significantly better”没有本次统计检验支持。当前主表 PAC-P1 的白盒/纯黑盒均值为 27.37/46.99，PNAP-YOLO 为 23.80/41.37；如采用当前实验，应同步更新比较叙述。

来源：

- ../../baselines/pnap_yolo_20261102/reports/20261108_141900/completed_metrics.csv
- ../../baselines/pnap_yolo_20261102/tables/comparison_best_with_pnap.csv
- ../../baselines/pnap_yolo_20261102/PROTOCOL.md
- 原始指标在 ../../baselines/pnap_yolo_20261102/sources/<source>/eval/<target>/pnap_best/metrics.json（final 同目录）

本次核对 72 个攻击指标文件及 36 个 Clean 文件：CSV 数值、源/目标关系、补丁标识、六目标补丁一致性、检测器权重摘要、评测字段均一致；best 的 6WB/30BB 均值与正式主表一致。复用已有完整评测，未重新训练或运行模型推理。`cells.csv` 保留 72 格未舍入结果、Clean、绝对下降及原始路径，`summary.csv` 包含逐源和总体均值，`validation.json` 保存核验范围。`export.py` 可重新生成所有导出。
'''
(OUT / 'README.md').write_text(report)
validation = dict(passed=True, export_date='2026-12-15', main_selection='best',
                  attack_metric_files=72, clean_metric_files=len(clean_paths),
                  wb_cells_per_selection=6, bb_cells_per_selection=30,
                  current_clean_values=clean_values, current_clean_mean=clean_mean,
                  historical_clean_inferred=[76.71, 95.90, 92.42, 95.10, 95.30, 81.39],
                  protocol_checked=protocol, inference_rerun=False,
                  best_wb_matches_main_table=True, best_bb_matches_main_table=True)
(OUT / 'validation.json').write_text(json.dumps(validation, ensure_ascii=False, indent=2) + '\n')
for selection in ['best', 'final']:
    wb_lines = [l for l in (OUT / f'whitebox_{selection}_row.tex').read_text().splitlines() if not l.startswith('%')]
    bb_lines = [l for l in (OUT / f'blackbox_{selection}_rows.tex').read_text().splitlines() if not l.startswith('%')]
    assert len(wb_lines) == 1 and wb_lines[0].count('&') == 7
    assert len(bb_lines) == 6 and all(l.count('&') == 8 for l in bb_lines)
    assert all(l.endswith(r'\\') for l in wb_lines + bb_lines)
for path in OUT.glob('*.tex'):
    content = re.sub(r'(?<!\\)%[^\n]*', '', path.read_text())
    assert content.count('{') == content.count('}'), path
print('Output:', OUT)
print('Verified 72 attack metric files and 36 clean files; best means match the main table.')
print(whitebox_row('best'))
print(transfer_rows('best', insert=True))
print('Files:', ', '.join(sorted(p.name for p in OUT.iterdir())))
