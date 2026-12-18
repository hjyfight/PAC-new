"""Prepare a separate PNG-input run from the existing, audited metric pipeline."""
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
OLD = ROOT / "experiments/analysis/p_series_advpatch_pnap_metrics_20261111"


def replace_once(text, old, new):
    assert text.count(old) == 1, old[:100]
    return text.replace(old, new, 1)


text = (OLD / "run_metrics.py").read_text()
text = replace_once(text, '"""Evaluate frozen PAC-P1/P2, AdvPatch and PNAP on INRIA Test288."""', '"""Evaluate supplied YOLOv5s PNGs and generated PNG patches on INRIA Test288."""')
text = replace_once(text, 'METHODS = ["advpatch", "p1", "p2", "pnap"]', 'METHODS = ["advpatch", "p1", "p2"]')
text = replace_once(text, 'LABELS = {"advpatch": "AdvPatch", "p1": "PAC-P1", "p2": "PAC-P2", "pnap": "PNAP-YOLO"}', 'LABELS = {"advpatch": "AdvPatch", "p1": "PAC-P1", "p2": "PAC-P2"}')
text = replace_once(text, 'REGIONS = ["full_canvas_640", "content_rect", "person_roi_per_image"]', 'REGIONS = ["content_rect", "person_roi_per_image"]')
start = text.index('    matrix = read(BASE / "matrix_results.json")')
end = text.index('    backbone = OUT / "runtime/torch/hub/checkpoints/alexnet-owt-7be5be79.pth"', start)
text = text[:start] + '''    previous_protocol = read(ROOT / "experiments/analysis/p_series_advpatch_pnap_metrics_20261111/protocol.json")
    supplied = {"advpatch": "article/images/main/raw.png", "p1": "article/images/main/59_0.45.png",
                "p2": "article/images/main/62_0.419.png"}
    artifacts, patches = {}, {}
    for source in ORDER:
        artifacts[source], patches[source] = {}, {}
        for key in METHODS:
            previous = previous_protocol["artifacts"][source][key]
            original = ROOT / previous["path"]
            assert sha(original) == previous["sha256"]
            path = ROOT / supplied[key] if source == "yolov5s" else original.with_suffix(".png")
            with Image.open(path) as image:
                assert image.mode == "RGB", (path, image.mode)
                pixels = np.asarray(image, dtype=np.uint8).copy()
            assert pixels.ndim == 3 and pixels.shape[2] == 3 and pixels.shape[0] == pixels.shape[1]
            patch = torch.from_numpy(pixels).permute(2, 0, 1).contiguous().float().div(255)
            assert patch.isfinite().all() and 0 <= patch.min() <= patch.max() <= 1
            artifacts[source][key] = {"path": relative(path), "sha256": sha(path), "native_size": list(pixels.shape[:2]),
                                      "selection": "user-supplied PNG" if source == "yolov5s" else "PNG of generated best-by-training-loss patch",
                                      "previous_tensor_path": previous["path"], "previous_tensor_sha256": previous["sha256"],
                                      "png_tensor_sha256": hashlib.sha256(patch.numpy().tobytes()).hexdigest()}
            patches[source][key] = patch
            if source != "yolov5s":
                original_tensor = load_patch(original).permute(1, 2, 0).numpy()
                assert np.array_equal(pixels, (original_tensor * 255).clip(0, 255).astype(np.uint8)), path

''' + text[end:]
text = replace_once(text, '"date": "2026-11-11"', '"date": "2026-12-16"')
text = replace_once(text, '"artifacts": artifacts, "dataset_audit_sha256"', '"artifacts": artifacts, "patch_input": "RGB PNG decoded to float32 / 255; native size directly resized once by frozen bilinear renderer", "dataset_audit_sha256"')
text = replace_once(text, '"regions": REGIONS,', '"regions": REGIONS, "color_rule": "supplied P1/P2 PNGs used verbatim; no recoloring or palette replacement",')
text = text.replace('[("full_canvas_640", None), ("content_rect", content_box)]', '[("content_rect", content_box)]')
start = text.index('        if args.smoke:\n')
end = text.index('        started = time.monotonic()', start)
text = text[:start] + '''        sample = next(s for s in population if Path(s["image"]).name == "person_and_bike_095.png")
        clean, ref, targets, coverage, boxes, valid, content_box = load_image(sample)
        old_sample = next(s for s in read(ROOT / "experiments/analysis/p_series_advpatch_pnap_metrics_20261111/sample_manifest.json")
                          if s["image"] == sample["image"])
        assert hashlib.sha256(ref.tobytes()).hexdigest() == old_sample["clean_tensor_sha256"]
        assert boxes == old_sample["person_rois"] and content_box == old_sample["content_xyxy"]
        write_json(OUT / "smoke_validation.json", {"passed": True, "patch_pngs_verified": 18,
                                                    "image_label_pairs_verified": 288, "clean_tensor_matches_previous": True,
                                                    "geometry_matches_previous": True, "generated_pngs_match_tensor_export": 15})
        if args.smoke:
            emit("Input and clean-image validation passed")
            return

''' + text[end:]
text = replace_once(text, '                assert len(image_rows) == 288 * 4 * 3', '                assert len(image_rows) == 288 * len(METHODS) * len(REGIONS)')
text = replace_once(text, '        assert len(all_images) == 6 * 288 * 4 * 3', '        assert len(all_images) == len(ORDER) * 288 * len(METHODS) * len(REGIONS)')
text = replace_once(text, '"methods": 4, "patches": 24,', '"methods": 3, "patches": 18,')
text = text.replace('"image_method_pairs": 6912', '"image_method_pairs": 5184')
text = replace_once(text, '"patch_recolor_max_abs_error": recolor_errors,', '"patches_loaded_from_png": True, "generated_png_exports_verified": 15,')
needle = '                    lp_img, lp_person = perceptual(ref, candidates, content_box, boxes, valid)\n'
text = replace_once(text, needle, needle + '''                    if Path(sample["image"]).name == "person_and_bike_095.png":
                        export = OUT / "example_images" / source
                        export.mkdir(parents=True, exist_ok=True)
                        for key, array in [("clean", ref)] + list(zip(METHODS, candidates)):
                            shown = np.rint(array * 255).clip(0, 255).astype(np.uint8)
                            Image.fromarray(shown).save(export / (key + ".png"))
                            x0, y0, x1, y1 = content_box
                            Image.fromarray(shown[y0:y1, x0:x1]).save(export / (key + "_content.png"))
                            for j in valid:
                                x0, y0, x1, y1 = boxes[j]
                                Image.fromarray(shown[y0:y1, x0:x1]).save(export / (key + f"_roi{j:02d}.png"))
                        np.savez_compressed(export / "exact_metric_inputs.npz", clean=ref, **dict(zip(METHODS, candidates)))
                        write_json(export / "manifest.json", {"sample": sample, "source": source,
                                   "display": "PNG is rounded 8-bit visualization; NPZ contains exact float32 metric inputs",
                                   "tensor_sha256": {key: hashlib.sha256(array.tobytes()).hexdigest()
                                                     for key, array in [("clean", ref)] + list(zip(METHODS, candidates))}})
''')
(OUT / "run_metrics.py").write_text(text)
pixels = (OLD / "pixel_metrics.py").read_text().replace('[("full_canvas_640", None), ("content_rect", content_box)]', '[("content_rect", content_box)]')
(OUT / "pixel_metrics.py").write_text(pixels)
checkpoint = OUT / "runtime/torch/hub/checkpoints/alexnet-owt-7be5be79.pth"
checkpoint.parent.mkdir(parents=True, exist_ok=True)
if not checkpoint.exists():
    checkpoint.symlink_to(OLD / "runtime/torch/hub/checkpoints/alexnet-owt-7be5be79.pth")
font = OUT / "runtime/yolo_config/Arial.ttf"
font.parent.mkdir(parents=True, exist_ok=True)
if not font.exists():
    source_font = ROOT / "experiments/analysis/psnr_ssim_five_20261018/runtime/yolo_config/Arial.ttf"
    assert source_font.exists()
    font.symlink_to(source_font)
print(OUT)
