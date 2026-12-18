from pathlib import Path
from decimal import Decimal, ROUND_HALF_UP
from statistics import mean
import csv
import json
import re

OUT = Path(__file__).resolve().parent
PROJECT = OUT.parents[2]
ATTACHMENT = Path('/home/huotianlin/.codex/attachments/2a3b2ffc-5e0d-487b-9531-12ca79bf58ba/Pasted text.txt')
MODELS = ['yolov2', 'yolov3', 'yolov4', 'yolov5s', 'yolov5m', 'fasterrcnn']
LABELS = ['Yolov2', 'Yolov3', 'Yolov4', 'Yolov5s', 'Yolov5m', 'Faster R-CNN']
D = Decimal
BASELINES = dict(zip(MODELS, map(D, ['76.71', '95.90', '92.42', '95.10', '95.30', '81.39'])))
BASELINE_AVG = sum(BASELINES.values()) / 6
QUANTUM = D('0.01')
ISSUES = []


def rounded(value):
    return value.quantize(QUANTUM, rounding=ROUND_HALF_UP)


def issue(kind, source, method, field, actual, expected):
    if abs(actual - expected) > QUANTUM:
        ISSUES.append(dict(kind=kind, source=source, method=method, field=field,
                           printed=str(actual), recomputed=str(rounded(expected))))


def parse_cell(text):
    numbers = re.findall(r'[+-]?\d+(?:\.\d+)?', text)
    assert len(numbers) == 2, (text, numbers)
    value, drop = map(D, numbers)
    if r'\uparrow' in text:
        drop = -drop
    return value, drop


raw = ATTACHMENT.read_text()
lines = raw.splitlines()
source = None
black = []
for index, line in enumerate(lines):
    match = re.search(r'\\multirow\{(\d+)\}\*\{([^}]+)\}', line)
    if match:
        source = MODELS[LABELS.index(match.group(2))]
    if source is None or '&' not in line or '$^' not in line:
        continue
    body = line.strip()
    assert body.endswith(r'\\'), line
    parts = [p.strip() for p in body[:-2].split('&')]
    assert len(parts) == 9, parts
    pairs = [parse_cell(p) for p in parts[2:]]
    black.append(dict(index=index, source=source, method=parts[1], parts=parts,
                      values=[v for v, _ in pairs[:-1]], drops=[d for _, d in pairs[:-1]],
                      avg=pairs[-1][0], avg_drop=pairs[-1][1]))
assert len(black) == 36

white_csv = PROJECT / 'experiments/analysis/paper_results_comparison_20261110/paper_whitebox.csv'
legacy_white = list(csv.DictReader(white_csv.open()))
white = {(r['method'], r['target']): D(r['map50_pct']) for r in legacy_white}
for row in legacy_white:
    issue('whitebox_cell_drop', '', row['method'], row['target'],
          D(row['decrease_pp']), BASELINES[row['target']] - D(row['map50_pct']))
for method in dict.fromkeys(r['method'] for r in legacy_white):
    group = [r for r in legacy_white if r['method'] == method]
    assert len(group) == 6
    expected = sum(D(r['map50_pct']) for r in group) / 6
    issue('whitebox_avg', '', method, 'Avg.', D(group[0]['printed_row_avg']), expected)

pnap_rows = [r for r in csv.DictReader((OUT / 'cells.csv').open()) if r['selection'] == 'best']
pnap = {(r['source'], r['target']): D(r['map50_pct']) for r in pnap_rows}
assert len(pnap) == 36
pnap_wb_line = next(line for line in (OUT / 'whitebox_best_row_historical_baseline.tex').read_text().splitlines()
                    if line.startswith('PNAP-YOLO'))
pnap_wb_pairs = [parse_cell(p) for p in pnap_wb_line.rstrip().removesuffix(r'\\').split('&')[1:]]
assert len(pnap_wb_pairs) == 7
for model, (value, drop) in zip(MODELS, pnap_wb_pairs[:-1]):
    assert value == rounded(pnap[model, model])
    assert drop == rounded(BASELINES[model] - pnap[model, model])
    white['PNAP-YOLO', model] = value
pnap_wb_avg = sum(pnap[m, m] for m in MODELS) / 6
assert pnap_wb_pairs[-1] == (rounded(pnap_wb_avg), rounded(BASELINE_AVG - pnap_wb_avg))

for row in black:
    expected_avg = sum(row['values']) / 6
    issue('blackbox_avg', row['source'], row['method'], 'Avg.', row['avg'], expected_avg)
    issue('blackbox_avg_drop', row['source'], row['method'], 'Avg. superscript',
          row['avg_drop'], BASELINE_AVG - expected_avg)
    for target, value, drop in zip(MODELS, row['values'], row['drops']):
        issue('blackbox_cell_drop', row['source'], row['method'], target, drop, BASELINES[target] - value)
    key = row['method'], row['source']
    if key in white:
        issue('cross_table_diagonal', row['source'], row['method'], row['source'],
              row['values'][MODELS.index(row['source'])], white[key])
    if row['method'] == 'PNAP-YOLO':
        for target, value, drop in zip(MODELS, row['values'], row['drops']):
            assert value == rounded(pnap[row['source'], target])
            assert drop == rounded(BASELINES[target] - pnap[row['source'], target])
        raw_avg = sum(pnap[row['source'], t] for t in MODELS) / 6
        assert row['avg'] == rounded(raw_avg)
        assert row['avg_drop'] == rounded(BASELINE_AVG - raw_avg)

# Prepare only corrections that do not require guessing a disputed historical main value.
safe_corrections = []
rankings = {}
for source in MODELS:
    group = [r for r in black if r['source'] == source]
    assert len(group) == 6
    ordered = sorted(group, key=lambda r: r['avg'])
    rankings[source] = [dict(method=r['method'], avg=str(r['avg'])) for r in ordered[:2]]
    for row in group:
        drop = row['avg_drop']
        if row['method'] == 'AdvPatch' or (source == 'yolov5m' and row['method'] == 'PAC-T1'):
            expected_drop = rounded(BASELINE_AVG - sum(row['values']) / 6)
            if drop != expected_drop:
                safe_corrections.append(dict(source=source, method=row['method'],
                                             old=str(drop), new=str(expected_drop)))
                drop = expected_drop
        value = f"{row['avg']:.2f}"
        if row is ordered[0]:
            value = r'\textbf{' + value + '}'
        elif row is ordered[1]:
            value = r'\uline{\textbf{' + value + '}}'
        arrow = r'\downarrow' if drop >= 0 else r'\uparrow'
        parts = list(row['parts'])
        parts[0] = parts[0].replace(r'\multirow{5}', r'\multirow{6}')
        parts[-1] = value + r'$^{(' + f'{abs(drop):.2f}' + arrow + r')}$'
        lines[row['index']] = ' & '.join(parts) + r'\\'

header = ('% Partial correction: fixes unambiguous average superscripts, multirow counts, and average rankings.\n'
          '% The PAC-P1/YOLOv3 diagonal discrepancy and the NAP/YOLOv4 disputed value remain unresolved.\n')
(OUT / 'blackbox_partial_corrections.tex').write_text(header + '\n'.join(lines) + '\n')
result = dict(historical_clean_mean=str(BASELINE_AVG), pnap_selection='best',
              pnap_whitebox_verified=True, pnap_blackbox_verified=True,
              legacy_whitebox_rows_checked=10, blackbox_rows_checked=36,
              issues=ISSUES, safe_avg_superscript_corrections=safe_corrections,
              expected_top_two_by_source=rankings)
(OUT / 'user_tables_audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
report = '# 用户白盒与黑盒表核对\n\n'
report += '按历史 Clean（76.71/95.90/92.42/95.10/95.30/81.39，平均89.47）核对。PNAP 使用 best，白盒7格及黑盒42格的主数值和上标均与未舍入原始结果一致。旧白盒10行未发现超过0.01的算术问题。\n\n'
report += '| 类型 | 训练源 | 方法 | 字段 | 表中值 | 按当前主数值重算 |\n|---|---|---|---|---:|---:|\n'
for item in ISSUES:
    report += '| ' + ' | '.join(str(item[k]) for k in ['kind', 'source', 'method', 'field', 'printed', 'recomputed']) + ' |\n'
report += '\n存在两处需回溯原始记录的历史主数值冲突：PAC-P1的YOLOv3白盒为39.90、迁移对角项为39.30；NAP的YOLOv4源→YOLOv3目标写59.90，但下降43.00及行均值50.79均对应主数值52.90。不能仅凭表格确定哪个历史主数值正确。\n\n'
report += 'blackbox_partial_corrections.tex只修正7处明确的Avg下降上标、6处multirow数量，以及加入PNAP后的Avg加粗/下划线排名；上述两处争议仍保留，文件不是最终无误版本。0.01的均值差异可能来自原始数值的舍入，不判为明确错误。\n\n'
report += '| 训练源 | Avg第一名 | Avg第二名 |\n|---|---|---|\n'
for source, rank in rankings.items():
    report += '| ' + source + ' | ' + rank[0]['method'] + ' ' + rank[0]['avg'] + ' | ' + rank[1]['method'] + ' ' + rank[1]['avg'] + ' |\n'
report += '\n核对的是所贴表格的数值一致性，没有重新运行模型，也不将历史与当前结果视为同一次评测。\n'
(OUT / 'user_tables_audit.md').write_text(report)
print(json.dumps(result, ensure_ascii=False, indent=2))
print('Report:', OUT / 'user_tables_audit.md')
print('Partial corrected table:', OUT / 'blackbox_partial_corrections.tex')
