from pathlib import Path
import csv
from statistics import mean

out = Path(__file__).resolve().parent
models = ['yolov2', 'yolov3', 'yolov4', 'yolov5s', 'yolov5m', 'fasterrcnn']
labels = ['Yolov2', 'Yolov3', 'Yolov4', 'Yolov5s', 'Yolov5m', 'Faster R-CNN']
historical = dict(zip(models, [76.71, 95.90, 92.42, 95.10, 95.30, 81.39]))
baseline_mean = mean(historical.values())
rows = [r for r in csv.DictReader((out / 'cells.csv').open()) if r['selection'] == 'best']
selected = {(r['source'], r['target']): r for r in rows}
assert len(selected) == 36


def cell(value, baseline):
    difference = baseline - value
    arrow = r'\downarrow' if difference >= 0 else r'\uparrow'
    return f'{value:.2f}' + r'$^{(' + f'{abs(difference):.2f}' + arrow + r')}$'


header = ('% Current PNAP-YOLO best results minus HISTORICAL clean baselines.\n'
          '% Historical clean: 76.71, 95.90, 92.42, 95.10, 95.30, 81.39; mean 89.47.\n'
          '% These differences do not measure attack degradation within one evaluation protocol.\n')
wb = [float(selected[m, m]['map50_pct']) for m in models]
wb_row = 'PNAP-YOLO & ' + ' & '.join(
    [cell(v, historical[m]) for m, v in zip(models, wb)]
    + [cell(mean(wb), baseline_mean)]) + r' \\'
(out / 'whitebox_best_row_historical_baseline.tex').write_text(header + wb_row + '\n')
bb_lines = []
derived = []
for source, label in zip(models, labels):
    values = [float(selected[source, t]['map50_pct']) for t in models]
    bb_lines.append('% ' + label + ' source')
    bb_lines.append('~ & PNAP-YOLO & ' + ' & '.join(
        [cell(v, historical[t]) for t, v in zip(models, values)]
        + [cell(mean(values), baseline_mean)]) + r' \\')
    for target, value in zip(models, values):
        derived.append(dict(source=source, target=target, current_pnap_map50_pct=value,
                            historical_clean_map50_pct=historical[target],
                            difference_from_historical_clean_pp=historical[target]-value,
                            actual_current_clean_map50_pct=selected[source, target]['clean_map50_pct'],
                            actual_current_attack_drop_pp=selected[source, target]['absolute_drop_pp']))
(out / 'blackbox_best_rows_historical_baseline.tex').write_text(
    header + '% Avg. includes all six target models, including the white-box diagonal.\n'
    + '% Up arrows indicate values above the historical clean baseline.\n'
    + '\n'.join(bb_lines) + '\n')
with (out / 'historical_baseline_differences.csv').open('w', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(derived[0]))
    writer.writeheader()
    writer.writerows(derived)
(out / 'historical_baseline_note.tex').write_text(
    r'\parbox{\textwidth}{\footnotesize PNAP-YOLO results are obtained from the current reproduction. Its superscripts denote differences from the historical clean baselines; the evaluation settings differ from those of the historical results.}' + '\n')
assert wb_row.count('&') == 7
assert len([l for l in bb_lines if not l.startswith('%')]) == 6
print('Historical clean mean:', f'{baseline_mean:.2f}')
print('PNAP white-box mean:', f'{mean(wb):.2f}')
print('Historical-baseline difference:', f'{baseline_mean-mean(wb):.2f}')
print(wb_row)
print('\n'.join(bb_lines))
print('Output:', out)
