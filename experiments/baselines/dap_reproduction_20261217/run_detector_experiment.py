#!/usr/bin/env python3
"""Independent detector training, frozen metrics, and white-box attack evaluation."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
TASK = Path(__file__).resolve().parent
ROOT = TASK.parents[2]
STUDY = TASK / "six_detectors_person_cosine_20261217"

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detector", choices=["yolov3", "yolov4", "yolov5s", "yolov5m", "fasterrcnn"], required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    source = args.detector
    smoke, run = STUDY / "smoke" / source, STUDY / "runs" / source
    metrics, attack = STUDY / "metrics" / source, STUDY / "attack" / source
    logs = STUDY / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    def execute(stage, script, arguments):
        log = logs / (source + "_" + stage + ".log")
        print(source + ": " + stage + "; log=" + str(log), flush=True)
        with log.open("a") as stream:
            subprocess.run([sys.executable, "-B", str(TASK / script), *map(str, arguments)], cwd=ROOT,
                           stdout=stream, stderr=subprocess.STDOUT, check=True)
    if not (smoke / "gradient_validation.json").exists():
        execute("smoke", "train_dap_models.py", ["--detector", source, "--output", smoke, "--device", args.device,
                "--batch-size", 2, "--micro-batch-size", 2, "--workers", 0, "--smoke"])
    assert json.loads((smoke / "gradient_validation.json").read_text())["passed"]
    if source == "fasterrcnn":
        assert json.loads((smoke / "native_forward_validation.json").read_text())["passed"]
    if not (run / "provenance.json").exists():
        execute("training", "train_dap_models.py", ["--detector", source, "--output", run, "--device", args.device,
                "--epochs", args.epochs, "--batch-size", 16, "--micro-batch-size", 4 if source == "fasterrcnn" else 16,
                "--workers", args.workers])
    assert json.loads((run / "status.json").read_text())["status"] == "complete"
    provenance = json.loads((run / "provenance.json").read_text())
    assert provenance["source"] == source and provenance["variant"] == "person_max_mean_cosine_squared"
    if not (metrics / "validation.json").exists():
        execute("metrics", "evaluate_patch.py", ["--patch", run / "best.png", "--provenance", run / "provenance.json",
                "--output", metrics, "--device", args.device, "--workers", args.workers])
    if not (attack / "summary.json").exists():
        execute("attack", "evaluate_detector_attack.py", ["--detector", source, "--run", run, "--output", attack,
                "--device", args.device, "--batch-size", 4 if source == "fasterrcnn" else 16])
    validation = json.loads((metrics / "validation.json").read_text())
    assert validation["passed"] and validation["images"] == 288 and validation["targets"] == 589
    result = json.loads((attack / "summary.json").read_text())
    assert result["source"] == source and result["original_png_sha256"] == provenance["patch_sha256"]
    (STUDY / (source + "_complete.json")).write_text(json.dumps({"complete": True, "source": source,
            "device": args.device, "run": str(run), "metrics": str(metrics), "attack": str(attack)}, indent=2)+"\n")
    print("COMPLETE " + source, flush=True)
if __name__ == "__main__":
    main()
