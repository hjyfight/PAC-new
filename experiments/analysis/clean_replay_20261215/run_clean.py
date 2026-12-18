"""Replay all six clean detectors and compare against the historical table."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone, timedelta
from statistics import mean
import argparse
import csv
import hashlib
import json
import os
import socket
import subprocess
import threading

BASE = Path(__file__).resolve().parent
PROJECT_ROOT = BASE.parents[2]
EVAL_ROOT = PROJECT_ROOT / 'experiments/baselines/yolov5-advpatch-cap-20260911'
PNAP = PROJECT_ROOT / 'experiments/baselines/pnap_yolo_20261102'
PYTHON = Path('/datacc05/huotianlin/miniconda3/envs/pac/bin/python')
MODELS = ['yolov2', 'yolov3', 'yolov4', 'yolov5s', 'yolov5m', 'fasterrcnn']
LABELS = dict(zip(MODELS, ['YOLOv2', 'YOLOv3', 'YOLOv4', 'YOLOv5s', 'YOLOv5m', 'Faster R-CNN']))
HISTORICAL = dict(zip(MODELS, [76.71, 95.90, 92.42, 95.10, 95.30, 81.39]))
parser = argparse.ArgumentParser()
parser.add_argument('--models', nargs='+', choices=MODELS, default=MODELS)
parser.add_argument('--run-dir')
args = parser.parse_args()
now = datetime.now(timezone(timedelta(hours=8)))
run_dir = Path(args.run_dir).resolve() if args.run_dir else BASE / ('run_' + now.strftime('%Y%m%d_%H%M%S'))
run_dir.mkdir(parents=True, exist_ok=True)
assert run_dir.is_relative_to(BASE)
config = json.loads((PNAP / 'protocol.json').read_text())
assert config['test_images'] == 288 and config['test_targets'] == 589
assert config['imgsz'] == 640 and config['conf_thres'] == 0.001
assert config['nms_iou'] == 0.6 and config['max_det'] == 300
assert config['preprocess'] == 'advpatch'
config.update(patches=[dict(id='clean', label='Clean', path=None, optimization_source=None)],
              optimization_source=None, evaluation_batch_size=8, clean_replay=True)
code_hashes = {}
for filename, recorded in config.get('source_code_sha256', {}).items():
    path = EVAL_ROOT / filename
    code_hashes[filename] = dict(recorded=recorded,
                                current=hashlib.sha256(path.read_bytes()).hexdigest())
metadata = dict(started_at=now.isoformat(), hostname=socket.gethostname(),
                models=args.models, physical_gpus=[0, 1, 2], evaluation_entry=str(EVAL_ROOT / 'eval_transfer.py'),
                python=str(PYTHON), source_protocol=str(PNAP / 'protocol.json'),
                historical_clean_inferred_from_supplied_table=HISTORICAL,
                code_hashes=code_hashes, code_matches_recorded=all(v['recorded'] == v['current'] for v in code_hashes.values()))
(run_dir / 'launch.json').write_text(json.dumps(metadata, indent=2) + '\n')
(BASE / 'latest.json').write_text(json.dumps(dict(run_dir=str(run_dir)), indent=2) + '\n')
states = {m: 'pending' for m in args.models}
lock = threading.Lock()


def group(gpu, models):
    for model in models:
        target_dir = run_dir / model
        target_dir.mkdir(exist_ok=True)
        manifest = target_dir / 'manifest.json'
        manifest.write_text(json.dumps(config, indent=2) + '\n')
        env = os.environ.copy()
        temp = run_dir / 'tmp' / model
        cache = run_dir / 'cache' / model
        temp.mkdir(parents=True, exist_ok=True)
        cache.mkdir(parents=True, exist_ok=True)
        env.update(CUDA_VISIBLE_DEVICES=str(gpu), PYTHONDONTWRITEBYTECODE='1',
                   PYTHONUNBUFFERED='1', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
                   TMPDIR=str(temp), XDG_CACHE_HOME=str(cache), TORCH_HOME=str(cache / 'torch'),
                   MPLCONFIGDIR=str(cache / 'matplotlib'))
        command = [str(PYTHON), '-B', str(EVAL_ROOT / 'eval_transfer.py'),
                   '--manifest', str(manifest), '--detector', model, '--device', 'cuda:0',
                   '--batch-size', '8', '--workers', '0', '--patches', 'clean']
        with lock:
            states[model] = 'running'
            print('START', model, 'GPU', gpu, 'log', target_dir / 'eval.log', flush=True)
        try:
            with (target_dir / 'eval.log').open('w') as log:
                result = subprocess.run(command, cwd=EVAL_ROOT, env=env, stdin=subprocess.DEVNULL,
                                        stdout=log, stderr=subprocess.STDOUT, timeout=1800)
            if result.returncode:
                raise RuntimeError(f'exit code {result.returncode}')
            metric = json.loads((target_dir / 'eval' / model / 'clean/metrics.json').read_text())
            assert metric['images'] == 288 and metric['targets'] == 589
            assert metric['patch'] is None and metric['patch_id'] == 'clean'
            assert metric['detector'] == model
            with lock:
                states[model] = 'complete'
                print('DONE', model, f"Clean={metric['map50_pct']:.8f}", flush=True)
        except Exception as error:
            with lock:
                states[model] = 'failed'
                print('FAILED', model, repr(error), 'see', target_dir / 'eval.log', flush=True)


print('RUN_DIR', run_dir, flush=True)
print('HOST', metadata['hostname'], 'CODE_MATCHES_RECORDED', metadata['code_matches_recorded'], flush=True)
groups = {gpu: [m for i, m in enumerate(args.models) if i % 3 == gpu] for gpu in range(3)}
with ThreadPoolExecutor(max_workers=3) as executor:
    pending = {executor.submit(group, gpu, models) for gpu, models in groups.items() if models}
    while pending:
        finished, pending = wait(pending, timeout=15, return_when=FIRST_COMPLETED)
        for future in finished:
            future.result()
        if pending:
            with lock:
                print('PROGRESS', json.dumps(states), flush=True)

results = []
for model in MODELS:
    path = run_dir / model / 'eval' / model / 'clean/metrics.json'
    if not path.exists():
        continue
    metric = json.loads(path.read_text())
    previous_path = PNAP / 'sources/yolov2/eval' / model / 'clean/metrics.json'
    previous = json.loads(previous_path.read_text())
    results.append(dict(model=model, historical_clean_map50_pct=HISTORICAL[model],
                        rerun_clean_map50_pct=metric['map50_pct'],
                        difference_from_historical_pp=metric['map50_pct'] - HISTORICAL[model],
                        previous_current_clean_map50_pct=previous['map50_pct'],
                        difference_from_previous_current_pp=metric['map50_pct'] - previous['map50_pct'],
                        images=metric['images'], targets=metric['targets'], seconds=metric['seconds'],
                        metrics_file=str(path), weights_sha256=metric['weights_sha256']))
if len(results) == 6:
    results.append(dict(model='Avg.', historical_clean_map50_pct=mean(HISTORICAL.values()),
                        rerun_clean_map50_pct=mean(r['rerun_clean_map50_pct'] for r in results),
                        difference_from_historical_pp=mean(r['difference_from_historical_pp'] for r in results),
                        previous_current_clean_map50_pct=mean(r['previous_current_clean_map50_pct'] for r in results),
                        difference_from_previous_current_pp=mean(r['difference_from_previous_current_pp'] for r in results),
                        images=288, targets=589, seconds='', metrics_file='', weights_sha256=''))
if results:
    with (run_dir / 'comparison.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    report = ('# 六模型 Clean 实际重跑与历史结果比较\n\n'
              '本次重新执行模型推理，不添加补丁。历史 Clean 从用户提供的论文表中“攻击值＋下降值”推算。\n\n'
              '| 模型 | 历史 Clean | 本次重跑 Clean | 差值（本次−历史，百分点） | 相对此前复现记录的差值 |\n'
              '|---|---:|---:|---:|---:|\n')
    for row in results:
        report += ('| ' + LABELS.get(row['model'], row['model']) + ' | '
                   + f"{row['historical_clean_map50_pct']:.2f} | {row['rerun_clean_map50_pct']:.2f} | "
                   + f"{row['difference_from_historical_pp']:+.2f} | {row['difference_from_previous_current_pp']:+.8f} |\n")
    report += ('\n协议：INRIA Test288/589 GT，person AP50，640 输入；原图居中 RGB127 填充至正方形后 PIL 双线性缩放。'
               'batch8，confidence=0.001，NMS IoU=0.6，max_det=300，无测试增强/EOT。AP 使用 IoU0.5 与 101 点 PR 插值。\n\n'
               '历史与当前的差值不能单独归因于算法或硬件，历史权重、图像处理和评测代码尚未完全对齐。'
               'launch.json 记录本次主机、调用入口、环境和代码摘要；逐模型 eval.log 与 metrics.json 保存原始运行结果。\n')
    (run_dir / 'report.md').write_text(report)
status = dict(states=states, completed_models=[r['model'] for r in results if r['model'] in MODELS],
              all_six_complete=len(results) == 7, inference_rerun=True,
              finished_at=datetime.now(timezone(timedelta(hours=8))).isoformat())
(run_dir / 'status.json').write_text(json.dumps(status, indent=2) + '\n')
print('FINAL_STATUS', json.dumps(status), flush=True)
print('REPORT', run_dir / 'report.md', flush=True)
for row in results:
    print(row['model'], f"{row['historical_clean_map50_pct']:.2f}",
          f"{row['rerun_clean_map50_pct']:.2f}", f"{row['difference_from_historical_pp']:+.2f}", flush=True)
if any(state == 'failed' for state in states.values()):
    raise SystemExit(1)
