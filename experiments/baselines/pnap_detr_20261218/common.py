"""Paths and isolated runtime for the PNAP-to-DETR extension."""

import hashlib
import json
import os
from pathlib import Path
import sys

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[2]
BASE = ROOT / "experiments/baselines/pnap_yolo_20261102"
CODE = ROOT / "experiments/ours/yolov5-advreal-recolor-20260910"
AUTHOR = BASE / "author"
SD_PATH = BASE / "weights/sd15"


def runtime():
    for key, leaf in {"HF_HOME": "hf", "TORCH_HOME": "torch", "XDG_CACHE_HOME": "cache",
                      "XDG_CONFIG_HOME": "config", "MPLCONFIGDIR": "mpl", "YOLO_CONFIG_DIR": "yolo",
                      "YOLOV5_CONFIG_DIR": "yolo", "TMPDIR": "tmp", "NUMBA_CACHE_DIR": "numba"}.items():
        path = RUN / "runtime" / leaf
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    os.environ.update(PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1", OMP_NUM_THREADS="2",
                      MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", MPLBACKEND="Agg",
                      WANDB_MODE="disabled", YOLOv5_AUTOINSTALL="false", TOKENIZERS_PARALLELISM="false",
                      HF_HUB_DISABLE_TELEMETRY="1")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(CODE))
    sys.path.insert(1, str(RUN / ".deps"))
    sys.path.append(str(BASE))


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()
