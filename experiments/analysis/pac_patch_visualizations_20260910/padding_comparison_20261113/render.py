"""Export paired padding views from the exact tensors used by the completed evaluation."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
METRICS = ROOT / "experiments/analysis/p_series_advpatch_pnap_metrics_20261111"
PILOT = ROOT / "experiments/analysis/psnr_ssim_five_20261018"
CODE = ROOT / "experiments/baselines/yolov5-tsea-nap-20260912"
for key, leaf in {"TMPDIR": "tmp", "XDG_CACHE_HOME": "cache", "XDG_CONFIG_HOME": "config",
                  "MPLCONFIGDIR": "mpl", "YOLOV5_CONFIG_DIR": "yolo", "TORCH_HOME": "torch"}.items():
    os.environ[key] = str(OUT / "runtime" / leaf)
    Path(os.environ[key]).mkdir(parents=True, exist_ok=True)
os.environ.update(PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  OPENBLAS_NUM_THREADS="1", MPLBACKEND="Agg", YOLOv5_AUTOINSTALL="false")
sys.dont_write_bytecode = True
sys.path.insert(0, str(CODE))

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from utils.patch import apply_patch, load_patch

METHODS = {"clean": "Clean", "advpatch": "AdvPatch", "p1": "PAC-P1", "p2": "PAC-P2", "pnap": "PNAP-YOLO"}
VIEWS = ["full_canvas_640", "content_rect"]
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tensor_sha(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def export_views(array, folder, box):
    pixels = np.rint(array.clip(0, 1) * 255).astype(np.uint8)
    x0, y0, x1, y1 = box
    views = {"full_canvas_640": pixels, "content_rect": pixels[y0:y1, x0:x1]}
    result = {}
    for view, values in views.items():
        path = OUT / "images" / folder / f"{view}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(values).save(path)
        with Image.open(path) as saved:
            assert np.array_equal(np.asarray(saved), values), path
        result[view] = str(path.relative_to(OUT))
    return result


def sheet(data, sample_ids, views, filename):
    """Preview images use the same 0.5 scale in both views; native PNGs stay untouched."""
    cell, gap, margin = 320, 16, 24
    width = margin * 2 + cell * 5 + gap * 4
    heights = {view: 320 if view == VIEWS[0] else 240 for view in VIEWS}
    height = 100 + sum(52 + sum(36 + heights[v] + 18 for v in views) for _ in sample_ids) + 36
    page = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(page)
    title_font = ImageFont.truetype(FONT, 28)
    label_font = ImageFont.truetype(FONT, 20)
    small_font = ImageFont.truetype(FONT, 16)
    draw.text((margin, 16), "YOLOv5s | Clean / AdvPatch / PAC-P1 / PAC-P2 / PNAP-YOLO", font=title_font, fill="#152333")
    draw.text((margin, 54), "INRIA Test | Same image, placement and patch pixels | Both views shown at 50% scale", font=small_font, fill="#516071")
    y = 100
    for sid in sample_ids:
        sample = next(s for s in data["samples"] if s["id"] == sid)
        draw.text((margin, y), sample["image"], font=label_font, fill="#152333")
        y += 30
        for method_index, label in enumerate(METHODS.values()):
            draw.text((margin + method_index * (cell + gap), y), label, font=small_font, fill="#152333")
        y += 22
        for view in views:
            caption = "With gray padding | 640 x 640" if view == VIEWS[0] else "Without padding | 640 x 480 | direct crop"
            draw.text((margin, y + 5), caption, font=small_font, fill="#516071")
            y += 36
            for method_index, method in enumerate(METHODS):
                asset = data["items"]["yolov5s"][sid][method]["images"][view]
                with Image.open(OUT / asset) as im:
                    preview = im.resize((im.width // 2, im.height // 2), Image.Resampling.LANCZOS)
                page.paste(preview, (margin + method_index * (cell + gap), y))
            y += heights[view] + 18
    draw.text((margin, height - 30), "Five examples fixed before this export (seed 20261018). Full evaluation: 288 images / 589 persons / six training sources.", font=small_font, fill="#516071")
    page.save(OUT / filename)


@torch.inference_mode()
def main():
    if (OUT / "validation.json").exists():
        raise SystemExit("Completed visualization exists; preserve it or use a separate output directory.")
    torch.set_num_threads(2)
    protocol = read(METRICS / "protocol.json")
    for relative, expected in protocol["renderer_code_sha256"].items():
        assert sha(CODE / relative) == expected, relative
    selection = read(PILOT / "selection.json")
    samples = {r["image"]: r for r in read(METRICS / "sample_manifest.json")}
    with (METRICS / "per_image.csv").open() as stream:
        scores = {(r["source"], r["image_id"], r["method"], r["region"]): r for r in csv.DictReader(stream)}
    patches = {}
    for source in protocol["sources"]:
        patches[source] = {}
        for method, artifact in protocol["artifacts"][source].items():
            path = ROOT / artifact["path"]
            assert sha(path) == artifact["sha256"], path
            patches[source][method] = load_patch(path).cpu()
    data = {"sources": protocol["sources"], "methods": METHODS, "samples": [],
            "items": {source: {} for source in protocol["sources"]}}
    hashes = []
    for chosen in selection["samples"]:
        sample = samples[chosen["image"]]
        sid = chosen["id"]
        for kind in ["image", "label"]:
            assert sha(Path(sample[kind])) == sample[kind + "_sha256"]
        with np.load(PILOT / "tensors" / f"{sid}.npz") as saved:
            reference = saved["clean"].copy()
            targets = torch.from_numpy(saved["targets"].copy())
            mask = saved["patch_mask"].copy()
        assert tensor_sha(reference) == sample["clean_tensor_sha256"]
        clean = torch.from_numpy(reference).permute(2, 0, 1).contiguous().unsqueeze(0)
        box = sample["content_xyxy"]
        assert (box[2] - box[0], box[3] - box[1]) == (640, 480)
        clean_files = export_views(reference, f"shared/{sid}/clean", box)
        data["samples"].append({"id": sid, "image_id": sample["image_id"], "image": Path(sample["image"]).name,
                                "content_xyxy": box, "persons": sample["targets"]})
        for source in protocol["sources"]:
            entries = {"clean": {"images": clean_files, "scores": {}}}
            for method, patch in patches[source].items():
                attacked = apply_patch(clean, targets, patch, 0.25)
                array = attacked[0].permute(1, 2, 0).contiguous().numpy()
                expected = scores[source, sample["image_id"], method, VIEWS[0]]["attacked_tensor_sha256"]
                assert tensor_sha(array) == expected, (source, sid, method)
                assert np.array_equal(array[~mask], reference[~mask])
                files = export_views(array, f"{source}/{sid}/{method}", box)
                entries[method] = {"images": files, "scores": {}}
                for view in VIEWS:
                    row = scores[source, sample["image_id"], method, view]
                    entries[method]["scores"][view] = {key: float(row[key]) for key in ["psnr_db", "ssim", "lpips"]}
                hashes.append({"source": source, "sample": sid, "method": method, "tensor_sha256": expected})
            data["items"][source][sid] = entries
        print(f"Exported {sid}: {Path(sample['image']).name}", flush=True)
    sheet(data, [s["id"] for s in data["samples"]], [VIEWS[0]], "with_padding_yolov5s.png")
    sheet(data, [s["id"] for s in data["samples"]], [VIEWS[1]], "without_padding_yolov5s.png")
    sheet(data, [data["samples"][0]["id"]], VIEWS, "paired_yolov5s_s01.png")
    template = (OUT / "gallery_template.html").read_text()
    (OUT / "index.html").write_text(template.replace("__GALLERY_DATA__", json.dumps(data, ensure_ascii=False)))
    write_json(OUT / "manifest.json", {"date": "2026-11-13", "metrics_directory": str(METRICS),
        "selection_file": str(PILOT / "selection.json"), "selection_seed": selection["seed"],
        "samples": data["samples"], "patches": protocol["artifacts"],
        "export": "round(clip(float32_RGB,0,1)*255); content_rect is a direct crop of the same exported pixels",
        "preview_scale": 0.5, "rendered_hashes": hashes})
    write_json(OUT / "validation.json", {"passed": True, "clean_tensors_match_full_evaluation": 5,
        "attacked_tensors_match_full_evaluation": len(hashes), "patches_sha256_verified": 24,
        "png_files_roundtrip_verified": len(hashes) * 2 + 10, "outside_patch_unchanged": True,
        "content_pngs_are_exact_crops": True, "metrics": "read from completed evaluation; not recomputed"})
    print("Complete: 250 native PNGs, 3 overview PNGs and index.html", flush=True)


if __name__ == "__main__":
    main()
