"""Prepare five baselines under the completed article-PNG metric protocol."""
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
PREVIOUS = ROOT / "experiments/analysis/article_png_metrics_20261216"
OLD = ROOT / "experiments/analysis/p_series_advpatch_pnap_metrics_20261111"


def once(text, old, new):
    assert text.count(old) == 1, old[:100]
    return text.replace(old, new, 1)


text = (PREVIOUS / "run_metrics.py").read_text()
text = once(text, 'METHODS = ["advpatch", "p1", "p2"]', 'METHODS = ["pnap", "nap", "tsea", "cap", "advreal"]')
text = once(text, 'LABELS = {"advpatch": "AdvPatch", "p1": "PAC-P1", "p2": "PAC-P2"}',
            'LABELS = {"pnap": "PNAP-YOLO", "nap": "NAP", "tsea": "T-SEA", "cap": "CAP", "advreal": "AdvReal-2D"}')
start = text.index('    previous_protocol = read(')
end = text.index('    backbone = OUT / "runtime/torch/hub/checkpoints/alexnet-owt-7be5be79.pth"', start)
text = text[:start] + '''    previous_protocol = read(ROOT / "experiments/analysis/p_series_advpatch_pnap_metrics_20261111/protocol.json")
    comparison = read(BASE / "matrix_results.json")["comparison_best"]
    artifacts, patches = {}, {}
    for source in ORDER:
        artifacts[source], patches[source] = {}, {}
        for key in METHODS:
            if key == "pnap":
                previous = previous_protocol["artifacts"][source][key]
                original = ROOT / previous["path"]
                expected_sha256 = previous["sha256"]
            else:
                cell = comparison[key]["cells"][source][source]
                original = Path(cell["patch_path"])
                expected_sha256 = cell["patch_sha256"]
            assert sha(original) == expected_sha256
            path = original.with_suffix(".png")
            with Image.open(path) as image:
                assert image.mode == "RGB", (path, image.mode)
                pixels = np.asarray(image, dtype=np.uint8).copy()
            assert pixels.ndim == 3 and pixels.shape[2] == 3 and pixels.shape[0] == pixels.shape[1]
            original_tensor = load_patch(original).permute(1, 2, 0).numpy()
            assert original_tensor.shape == pixels.shape
            truncated = np.array_equal(pixels, (original_tensor * 255).clip(0, 255).astype(np.uint8))
            rounded = np.array_equal(pixels, np.rint(original_tensor * 255).clip(0, 255).astype(np.uint8))
            assert truncated or rounded, path
            patch = torch.from_numpy(pixels).permute(2, 0, 1).contiguous().float().div(255)
            assert patch.isfinite().all() and 0 <= patch.min() <= patch.max() <= 1
            artifacts[source][key] = {"path": relative(path), "sha256": sha(path), "native_size": list(pixels.shape[:2]),
                                      "selection": "PNG of generated best-by-training-loss patch",
                                      "previous_tensor_path": relative(original), "previous_tensor_sha256": expected_sha256,
                                      "png_tensor_sha256": hashlib.sha256(patch.numpy().tobytes()).hexdigest(),
                                      "export_rule": "truncate" if truncated else "round-to-nearest"}
            patches[source][key] = patch

''' + text[end:]
text = once(text, '"color_rule": "supplied P1/P2 PNGs used verbatim; no recoloring or palette replacement"',
            '"comparison_run": "same pixel preprocessing, placement, regions, LPIPS weights and aggregation as article_png_metrics_20261216"')
text = text.replace('"patch_pngs_verified": 18', '"patch_pngs_verified": 30')
text = text.replace('"generated_pngs_match_tensor_export": 15', '"generated_pngs_match_tensor_export": 30')
text = text.replace('"methods": 3, "patches": 18', '"methods": 5, "patches": 30')
text = text.replace('"image_method_pairs": 5184', '"image_method_pairs": 8640')
text = text.replace('"generated_png_exports_verified": 15', '"generated_png_exports_verified": 30')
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
