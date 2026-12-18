"""Prepare two screenshot-patch evaluations using the audited PNG pipeline."""
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
PREVIOUS = ROOT / "experiments/analysis/article_png_baselines_20261216"
OLD = ROOT / "experiments/analysis/p_series_advpatch_pnap_metrics_20261111"


def once(text, old, new):
    assert text.count(old) == 1, old[:100]
    return text.replace(old, new, 1)


text = (PREVIOUS / "run_metrics.py").read_text()
text = once(text, 'METHODS = ["pnap", "nap", "tsea", "cap", "advreal"]', 'METHODS = ["dap_dog", "dap_bicycle"]')
text = once(text, 'LABELS = {"pnap": "PNAP-YOLO", "nap": "NAP", "tsea": "T-SEA", "cap": "CAP", "advreal": "AdvReal-2D"}',
            'LABELS = {"dap_dog": "DAP paper screenshot (dog)", "dap_bicycle": "DAP paper screenshot (bicycle)"}')
text = once(text, 'ORDER = ["yolov2", "yolov3", "yolov4", "yolov5s", "yolov5m", "fasterrcnn"]', 'ORDER = ["paper_fig3"]')
start = text.index('    previous_protocol = read(')
end = text.index('    backbone = OUT / "runtime/torch/hub/checkpoints/alexnet-owt-7be5be79.pth"', start)
text = text[:start] + '''    crop_manifest = read(OUT / "crop_manifest.json")
    artifacts, patches = {"paper_fig3": {}}, {"paper_fig3": {}}
    for key in METHODS:
        item = crop_manifest["patches"][key]
        path = Path(item["path"])
        assert sha(path) == item["sha256"]
        with Image.open(path) as image:
            assert image.mode == "RGB"
            pixels = np.asarray(image, dtype=np.uint8).copy()
        assert pixels.shape == (130, 130, 3)
        patch = torch.from_numpy(pixels).permute(2, 0, 1).contiguous().float().div(255)
        artifacts["paper_fig3"][key] = {"path": relative(path), "sha256": sha(path), "native_size": [130, 130],
                                      "selection": "formal CVPR 2024 paper figure 3(a), cropped at 300 DPI",
                                      "box_xyxy_on_page": item["box_xyxy_on_page"],
                                      "png_tensor_sha256": hashlib.sha256(patch.numpy().tobytes()).hexdigest()}
        patches["paper_fig3"][key] = patch

''' + text[end:]
text = text.replace('"date": "2026-12-16"', '"date": "2026-12-17"')
text = text.replace('"aggregation": "288 images equally weighted; overall six fixed training sources equally weighted"',
                    '"aggregation": "within-image person ROIs equally weighted, then 288 images equally weighted; one screenshot per method"')
text = text.replace('"patch_pngs_verified": 30', '"patch_pngs_verified": 2')
text = text.replace('"generated_pngs_match_tensor_export": 30', '"paper_screenshot_crops_verified": 2')
text = text.replace('"methods": 5, "patches": 30', '"methods": 2, "patches": 2')
text = text.replace('"image_method_pairs": 8640', '"image_method_pairs": 576')
text = text.replace('"generated_png_exports_verified": 30', '"paper_screenshot_crops_verified": 2')
text = text.replace('"sources": 6', '"sources": 1')
text = text.replace('"sources_total": 6', '"sources_total": 1')
text = text.replace('assert all(len(group) == 6 for group in groups.values())', 'assert all(len(group) == 1 for group in groups.values())')
text = once(text, '"comparison_run": "same pixel preprocessing, placement, regions, LPIPS weights and aggregation as article_png_metrics_20261216"',
            '"paper_crop_manifest": crop_manifest, "comparison_run": "same image preprocessing, placement, regions and LPIPS; screenshot patches evaluated individually"')
(OUT / "run_metrics.py").write_text(text)
(OUT / "pixel_metrics.py").write_text((PREVIOUS / "pixel_metrics.py").read_text())
checkpoint = OUT / "runtime/torch/hub/checkpoints/alexnet-owt-7be5be79.pth"
checkpoint.parent.mkdir(parents=True, exist_ok=True)
if not checkpoint.exists():
    checkpoint.symlink_to(OLD / "runtime/torch/hub/checkpoints/alexnet-owt-7be5be79.pth")
font = OUT / "runtime/yolo_config/Arial.ttf"
font.parent.mkdir(parents=True, exist_ok=True)
if not font.exists():
    font.symlink_to(ROOT / "experiments/analysis/psnr_ssim_five_20261018/runtime/yolo_config/Arial.ttf")
print(OUT)
