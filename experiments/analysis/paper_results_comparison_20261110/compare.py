#!/usr/bin/env python3
"""Read manuscript tables and saved metrics; do not run models or edit inputs."""

import csv
import hashlib
import io
import json
import math
import re
from collections import Counter
from pathlib import Path
from statistics import fmean


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
PAPER = "article/cas-sc-sample.tex"
BASE = "experiments/baselines/"
MATRIX = BASE + "tsea_nap_20260912/matrix_results.json"
CURRENT_CSV = BASE + "pnap_yolo_20261102/tables/comparison_best_with_pnap.csv"
PNAP_CSV = BASE + "pnap_yolo_20261102/tables/comparison.csv"
WB_CSV = BASE + "advpatch_cap_completion_20260911/tables/whitebox_best.csv"
ORDER = ["yolov2", "yolov3", "yolov4", "yolov5s", "yolov5m", "fasterrcnn"]
SUBSET = ["yolov4", "yolov5s", "fasterrcnn"]
NAMES = dict(zip(ORDER, ["YOLOv2", "YOLOv3", "YOLOv4", "YOLOv5s", "YOLOv5m", "Faster R-CNN"]))
LABELS = {
    "advpatch": "AdvPatch", "p1": "PAC-P1", "p2": "PAC-P2",
    "cap": "CAP", "cap_bc1": "PAC(CAP, Bc1)", "cap_bc2": "PAC(CAP, Bc2)",
    "advreal": "AdvReal", "advreal_bc1": "PAC-R1* (AdvReal)",
    "advreal_bc2": "PAC-R2* (AdvReal)", "tsea": "T-SEA",
    "tsea_bc1": "PAC(T-SEA, Bc1)", "tsea_bc2": "PAC(T-SEA, Bc2)",
    "nap": "NAP", "pnap": "PNAP-YOLO",
}
inputs = {}
cache = {}


def resolve(name):
    path = Path(name)
    if not path.is_absolute():
        return ROOT / path
    # Saved metrics contain absolute paths from the original workspace.
    if "/PAC-yolo/" in str(path):
        return ROOT / str(path).split("/PAC-yolo/", 1)[1]
    path.relative_to(ROOT)  # Refuse unexpected external input paths.
    return path


def read(name):
    path = resolve(name)
    relative = str(path.relative_to(ROOT))
    if relative not in cache:
        data = path.read_bytes()
        inputs[relative] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
        cache[relative] = data.decode("utf-8")
    return cache[relative]


def load_json(name):
    return json.loads(read(name))


def load_csv(name):
    return list(csv.DictReader(io.StringIO(read(name))))


def write_csv(name, rows):
    assert rows, name
    with (OUT / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def nums(cell):
    return [float(v) for v in re.findall(r"[-+]?\d+(?:\.\d+)?", cell)]


active = "\n".join(re.sub(r"(?<!\\)%.*", "", line) for line in read(PAPER).splitlines())
tables = {}
for match in re.finditer(r"\\begin\{(table\*?)\}(.*?)\\end\{\1\}", active, re.S):
    body = match.group(2)
    for label in re.findall(r"\\label\{([^}]+)\}", body):
        assert label not in tables, label
        tables[label] = (body, active.count("\n", 0, match.start(2)) + 1)


def rows(label, columns):
    body, start = tables[label]
    for offset, line in enumerate(body.splitlines()):
        cells = [cell.strip() for cell in line.split("&")]
        if len(cells) == columns and re.search(r"\d", cells[-1]):
            yield cells, start + offset


wb = {}
for cells, line in rows("table1", 8):
    vals = [nums(cell) for cell in cells[1:]]
    assert all(len(v) == 2 for v in vals), (line, vals)
    wb[cells[0]] = {"values": [v[0] for v in vals[:6]], "decreases": [v[1] for v in vals[:6]],
                    "printed_avg": vals[6][0], "printed_decrease": vals[6][1], "paper_line": line}
assert len(wb) == 10


def transfer_rows(label, columns, method_count, model_order):
    result = {}
    source = None
    sources = []
    source_map = {v.lower(): k for k, v in NAMES.items()}
    source_map["yolov5"] = "yolov5s"  # Manuscript omits the suffix: disclosed in report.
    for cells, line in rows(label, columns):
        if "multirow" in cells[0]:
            source_name = re.search(r"(Yolov[234]|Yolov5[sm]?|Faster R-CNN)", cells[0], re.I).group()
            source = source_map[source_name.lower()]
            sources.append(source)
        assert source in model_order, (label, line, source)
        vals = [nums(cell) for cell in cells[2:]]
        assert len(vals) == len(model_order) + 1
        result[(source, cells[1])] = {"values": [v[0] for v in vals[:-1]],
                                     "printed_avg": vals[-1][0], "paper_line": line,
                                     "decreases": [v[1] for v in vals[:-1]] if len(vals[0]) == 2 else [],
                                     "printed_decrease": vals[-1][1] if len(vals[-1]) == 2 else None}
    assert sources == model_order, (label, sources)
    assert len(result) == len(model_order) * method_count
    return result


bb = transfer_rows("table3", 9, 5, ORDER)
tsea = transfer_rows("new_baseline", 6, 2, SUBSET)
shared = {"AdvPatch": "advpatch", "NAP": "nap", "PAC-P1": "p1", "PAC-P2": "p2"}
combined = load_json(MATRIX)
assert combined["model_order"] == ORDER and combined["complete"]
current = {key: entry["cells"] for key, entry in combined["comparison_best"].items()}
current["pnap"] = {model: {} for model in ORDER}
for row in load_csv(PNAP_CSV):
    if row["checkpoint"] == "best":
        assert row["status"] == "complete"
        current["pnap"][row["source"]][row["target"]] = {
            "map50_pct": float(row["map50_pct"]), "metrics_path": row["metrics_file"],
        }
assert set(current) == set(LABELS)

saved_means = {row["method"]: row for row in load_csv(CURRENT_CSV)}
current_means = {}
raw_count = 0
protocol_counts = {k: Counter() for k in ["images", "targets", "imgsz", "batch_size", "conf_thres", "nms_iou", "max_det", "eot", "patch_area_fraction"]}


def verify_metric(cell):
    global raw_count
    raw = load_json(cell["metrics_path"])
    assert math.isclose(raw["map50_pct"], cell["map50_pct"], abs_tol=1e-9, rel_tol=0), cell
    raw_count += 1
    return raw


for key, cells in current.items():
    assert set(cells) == set(ORDER)
    for source in ORDER:
        assert set(cells[source]) == set(ORDER)
        for target in ORDER:
            raw = verify_metric(cells[source][target])
            for field, counts in protocol_counts.items():
                counts[str(raw.get(field, "missing"))] += 1
    avgs = {"wb": fmean(cells[m][m]["map50_pct"] for m in ORDER),
            "bb": fmean(cells[s][t]["map50_pct"] for s in ORDER for t in ORDER if s != t)}
    saved = saved_means[LABELS[key]]
    assert (int(saved["wb_cells"]), int(saved["bb_cells"])) == (6, 30)
    for relation in ["wb", "bb"]:
        assert math.isclose(avgs[relation], float(saved[relation + "_map50"]), abs_tol=1e-9, rel_tol=0)
    current_means[key] = avgs

summary = []
matched_wb = []
for method, key in shared.items():
    paper = wb[method]
    for model, value in zip(ORDER, paper["values"]):
        cell = current[key][model][model]
        matched_wb.append({"method": method, "model": model, "paper_map50_pct": value,
                           "current_map50_pct": cell["map50_pct"], "delta_pp": cell["map50_pct"] - value,
                           "paper_line": paper["paper_line"], "metrics_path": str(resolve(cell["metrics_path"]).relative_to(ROOT))})
    summary.append({"scope": "WB_6", "method": method, "paper_mean_pct": paper["printed_avg"],
                    "paper_mean_rule": "printed_table1_avg", "current_mean_pct": current_means[key]["wb"],
                    "delta_pp": current_means[key]["wb"] - paper["printed_avg"], "cells": 6})

matched_bb = []
bb_by_source = []
for method in ["AdvPatch", "NAP", "PAC-P1"]:
    key = shared[method]
    for source in ORDER:
        paper = bb[(source, method)]
        for target, value in zip(ORDER, paper["values"]):
            if source == target:
                continue
            cell = current[key][source][target]
            matched_bb.append({"method": method, "source": source, "target": target, "paper_map50_pct": value,
                               "current_map50_pct": cell["map50_pct"], "delta_pp": cell["map50_pct"] - value,
                               "paper_line": paper["paper_line"], "metrics_path": str(resolve(cell["metrics_path"]).relative_to(ROOT))})
        old = fmean(v for t, v in zip(ORDER, paper["values"]) if t != source)
        new = fmean(current[key][source][t]["map50_pct"] for t in ORDER if t != source)
        bb_by_source.append({"method": method, "source": source, "paper_bb5_pct": old,
                             "current_bb5_pct": new, "delta_pp": new - old,
                             "paper_printed_all6_avg": paper["printed_avg"]})
    old = fmean(row["paper_map50_pct"] for row in matched_bb if row["method"] == method)
    new = current_means[key]["bb"]
    summary.append({"scope": "BB_30", "method": method, "paper_mean_pct": old,
                    "paper_mean_rule": "table3_off_diagonal_recomputed", "current_mean_pct": new,
                    "delta_pp": new - old, "cells": 30})

tsea_cells = []
for method, key in [("T-SEA", "tsea"), ("PAC(T-SEA, Bc1)", "tsea_bc1")]:
    paper_method = "T-SEA" if key == "tsea" else "PAC-P1"
    for source in SUBSET:
        row = tsea[(source, paper_method)]
        for target, value in zip(SUBSET, row["values"]):
            cell = current[key][source][target]
            tsea_cells.append({"method": method, "source": source, "target": target,
                               "paper_map50_pct": value, "current_map50_pct": cell["map50_pct"],
                               "delta_pp": cell["map50_pct"] - value, "paper_line": row["paper_line"],
                               "metrics_path": str(resolve(cell["metrics_path"]).relative_to(ROOT))})
    group = [row for row in tsea_cells if row["method"] == method]
    old, new = (fmean(row[field] for row in group) for field in ["paper_map50_pct", "current_map50_pct"])
    summary.append({"scope": "TSEA_same_3x3", "method": method, "paper_mean_pct": old,
                    "paper_mean_rule": "new_baseline_9_cells_recomputed_Yolov5_assumed_v5s", "current_mean_pct": new,
                    "delta_pp": new - old, "cells": 9})

clean = [a + b for a, b in zip(wb["Gray"]["values"], wb["Gray"]["decreases"])]
for row in wb.values():
    assert all(abs(a + b - c) < 1e-8 for a, b, c in zip(row["values"], row["decreases"], clean))
current_clean = next(row for row in load_csv(WB_CSV) if row["Method"] == "Clean")
controls = []
for i, model in enumerate(ORDER):
    gray = combined["gray_controls"][model]
    verify_metric(gray)
    for control, old, new in [("Clean_inferred_from_paper", clean[i], float(current_clean[model])),
                               ("Gray", wb["Gray"]["values"][i], gray["map50_pct"])]:
        controls.append({"control": control, "model": model, "paper_map50_pct": old,
                         "current_map50_pct": new, "delta_pp": new - old})

issues = []


def issue(label, method, source, target, kind, printed, recomputed, line):
    if abs(printed - recomputed) > 0.01000001:
        issues.append({"table": label, "method": method, "source": source, "target": target,
                       "kind": kind, "printed_value": printed, "recomputed_or_other_table_value": recomputed,
                       "difference": printed - recomputed, "paper_line": line})


for method, row in wb.items():
    issue("table1", method, "", "", "row_mean", row["printed_avg"], fmean(row["values"]), row["paper_line"])
    issue("table1", method, "", "", "decrease_mean", row["printed_decrease"], fmean(row["decreases"]), row["paper_line"])
for label, entries, order in [("table3", bb, ORDER), ("new_baseline", tsea, SUBSET)]:
    for (source, method), row in entries.items():
        issue(label, method, source, "", "row_mean", row["printed_avg"], fmean(row["values"]), row["paper_line"])
        if row["decreases"]:
            issue(label, method, source, "", "decrease_mean", row["printed_decrease"], fmean(row["decreases"]), row["paper_line"])
            for target, value, decrease, c in zip(order, row["values"], row["decreases"], clean):
                issue(label, method, source, target, "decrease_vs_inferred_clean", decrease, c - value, row["paper_line"])
        if label == "table3":
            idx = order.index(source)
            issue(label, method, source, source, "diagonal_vs_table1", row["values"][idx], wb[method]["values"][idx], row["paper_line"])

for name, data in [("summary.csv", summary), ("whitebox_cells.csv", matched_wb),
                   ("blackbox_cells.csv", matched_bb), ("blackbox_by_source.csv", bb_by_source),
                   ("tsea_matched_3x3.csv", tsea_cells), ("controls.csv", controls),
                   ("paper_arithmetic_issues.csv", issues)]:
    write_csv(name, data)
write_csv("current_all_methods.csv", [{"method": LABELS[k], "wb6_map50_pct": v["wb"], "bb30_map50_pct": v["bb"]}
                                      for k, v in current_means.items()])
paper_wb = [{"method": m, "target": target, "map50_pct": value, "decrease_pp": decrease,
             "printed_row_avg": row["printed_avg"], "paper_line": row["paper_line"]}
            for m, row in wb.items() for target, value, decrease in zip(ORDER, row["values"], row["decreases"])]
paper_bb = [{"method": m, "source": source, "target": target, "map50_pct": value,
             "relation": "WB" if source == target else "BB", "printed_all6_avg": row["printed_avg"], "paper_line": row["paper_line"]}
            for (source, m), row in bb.items() for target, value in zip(ORDER, row["values"])]
write_csv("paper_whitebox.csv", paper_wb)
write_csv("paper_transfer.csv", paper_bb)

# Supporting evidence is hashed alongside quantitative inputs for review.
for path in [
    "AGENTS.md", BASE + "tsea_nap_20260912/PROTOCOL.md",
    BASE + "advpatch_cap_completion_20260911/PROTOCOL.md",
    BASE + "pnap_yolo_20261102/PROTOCOL.md",
    BASE + "advpatch_audit_20261110/report.md",
    BASE + "advpatch_seed_audit_20261110/report.md",
    BASE + "advpatch_objonly_yolov5s_20261110/report.md",
    "experiments/analysis/psnr_ssim_five_20261018/summary.csv",
    "experiments/analysis/psnr_ssim_five_20261018/report.md",
    "article/当前修订任务清单_20261018.md",
]:
    read(path)

validation = {
    "raw_attack_metrics_checked": raw_count - 6,
    "raw_gray_metrics_checked": 6,
    "current_method_means_checked": len(current_means),
    "cells_per_method": {"WB": 6, "BB": 30},
    "map50_equality_tolerance_pp": 1e-9,
    "metric_protocol_field_distributions": {k: dict(v) for k, v in protocol_counts.items()},
    "paper_WB_cells_parsed": len(paper_wb), "paper_transfer_cells_parsed": len(paper_bb),
    "paper_TSEA_cells_parsed": len(tsea_cells),
    "arithmetic_issues_above_0_01": len(issues),
    "paper_Yolov5_source_assumption": "yolov5s",
    "models_rerun": False, "training_rerun": False,
}
write_json("validation.json", validation)
write_json("source_manifest.json", {"inputs": inputs, "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
print(json.dumps({"summary": summary, "issues": issues, "validation": validation}, ensure_ascii=False, indent=2))
