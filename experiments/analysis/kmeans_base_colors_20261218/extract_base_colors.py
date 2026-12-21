"""Extract reproducible RGB base colors from images or person-background rings."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits


def extract_base_colors(image, k=3, seed=0, max_samples=50000, mask=None):
    """Return K RGB centroids (0..255) and counts over all selected pixels.

    `image` is an H x W x 3 RGB array in 0..255, not a normalized tensor.
    `mask` selects pixels for both fitting and counting. Fitting uses a seeded
    sample when necessary; proportions use every selected pixel. Colors are
    ordered by descending occupancy, with RGB values breaking ties. If fewer
    than K colors occur in the sample, repeat the dominant centroid with zero
    occupancy so the palette remains K x 3 (required by PAC-P when K=3).
    """
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must have shape (height, width, 3), in RGB order")
    if not np.isfinite(image).all() or np.any(image < 0) or np.any(image > 255):
        raise ValueError("image RGB values must be finite and within 0..255")
    if not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError("k must be a positive integer")
    if not isinstance(max_samples, (int, np.integer)) or max_samples < k:
        raise ValueError("max_samples must be an integer at least k")
    if mask is None:
        pixels = image.reshape(-1, 3)
    else:
        mask = np.asarray(mask)
        if mask.shape != image.shape[:2] or mask.dtype != np.bool_:
            raise ValueError("mask must be a boolean array matching image height and width")
        pixels = image[mask]
    if not len(pixels):
        raise ValueError("no pixels selected for base-color extraction")

    started = perf_counter()
    if len(pixels) > max_samples:
        indices = np.random.default_rng(seed).choice(len(pixels), max_samples, replace=False)
        sample = pixels[indices]
    else:
        sample = pixels
    sample = sample.astype(np.float64)
    effective_k = min(k, len(np.unique(sample, axis=0)))
    with threadpool_limits(limits=1):
        model = KMeans(n_clusters=effective_k, random_state=seed, n_init=10, max_iter=300, algorithm="lloyd")
        model.fit(sample)
        counts = np.zeros(effective_k, dtype=np.int64)
        for start in range(0, len(pixels), max_samples):
            labels = model.predict(pixels[start:start + max_samples].astype(np.float64))
            counts += np.bincount(labels, minlength=effective_k)
    colors = model.cluster_centers_.clip(0, 255)
    order = np.lexsort((colors[:, 2], colors[:, 1], colors[:, 0], -counts))
    colors, counts = colors[order], counts[order]
    if effective_k < k:
        colors = np.concatenate((colors, np.repeat(colors[:1], k - effective_k, axis=0)))
        counts = np.pad(counts, (0, k - effective_k))
    colors8 = np.rint(colors).astype(np.uint8)
    return {
        "base_colors_rgb": colors.tolist(),
        "base_colors_rgb8": colors8.tolist(),
        "hex": ["#" + "".join(f"{int(v):02x}" for v in color) for color in colors8],
        "counts": counts.tolist(),
        "proportions": (counts / len(pixels)).tolist(),
        "selected_pixels": len(pixels),
        "sampled_pixels": len(sample),
        "effective_k": effective_k,
        "seed": seed,
        "kmeans_ms": (perf_counter() - started) * 1000,
    }


def box_mask(shape, boxes, scale=1.0):
    """Rasterize xyxy boxes with outward rounding, clipping to the native image."""
    height, width = shape[:2]
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    if not np.isfinite(boxes).all() or np.any(boxes[:, 2:] <= boxes[:, :2]):
        raise ValueError("boxes must be finite xyxy coordinates with positive width and height")
    mask = np.zeros((height, width), dtype=bool)
    for x1, y1, x2, y2 in boxes:
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        half_w, half_h = (x2 - x1) * scale / 2, (y2 - y1) * scale / 2
        left, right = np.clip([np.floor(cx - half_w), np.ceil(cx + half_w)], 0, width).astype(int)
        top, bottom = np.clip([np.floor(cy - half_h), np.ceil(cy + half_h)], 0, height).astype(int)
        mask[top:bottom, left:right] = True
    return mask


def read_person_boxes(path, width, height, person_class=0):
    """Read YOLO `class cx cy w h` labels and return native-image person xyxy."""
    boxes = []
    for line_no, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        values = np.asarray([float(value) for value in line.split()])
        if (
            len(values) != 5 or not np.isfinite(values).all()
            or values[0] < 0 or values[0] != int(values[0])
            or np.any(values[1:] < 0) or np.any(values[1:] > 1) or np.any(values[3:] <= 0)
        ):
            raise ValueError(f"{path}:{line_no}: expected YOLO class cx cy w h in 0..1")
        if int(values[0]) == person_class:
            _, cx, cy, bw, bh = values
            boxes.append([(cx - bw / 2) * width, (cy - bh / 2) * height,
                          (cx + bw / 2) * width, (cy + bh / 2) * height])
    return np.asarray(boxes, dtype=np.float64).reshape(-1, 4)


def extract_image_palettes(image, boxes=None, region="image", ring_scale=2.0, **kwargs):
    """Extract one image/background palette, or one ring palette per person.

    All person boxes are excluded from every background mask. An empty ring
    falls back to the full person-free background and records the reason.
    An entirely occluded background raises an error instead of using people.
    """
    image = np.asarray(image)
    if region not in ("image", "background", "ring"):
        raise ValueError("region must be image, background, or ring")
    if region != "image" and boxes is None:
        raise ValueError("person boxes are required for background/ring extraction")
    if region == "ring" and (not np.isfinite(ring_scale) or ring_scale <= 1):
        raise ValueError("ring_scale must be greater than one")
    boxes = np.asarray(boxes if boxes is not None else [], dtype=np.float64).reshape(-1, 4)
    background = ~box_mask(image.shape, boxes)
    targets = list(enumerate(boxes)) if region == "ring" and len(boxes) else [(None, None)]
    records = []
    for target_index, target in targets:
        fallback = None
        used_region = region
        mask = np.ones(image.shape[:2], dtype=bool) if region == "image" else background
        if region == "ring":
            if target is None:
                fallback = "no_person_boxes"
            else:
                mask = box_mask(image.shape, [target], scale=ring_scale) & background
                if not mask.any():
                    mask = background
                    fallback = "empty_ring"
            if fallback:
                used_region = "background"
        result = extract_base_colors(image, mask=mask, **kwargs)
        result.update(target_index=target_index, target_box_xyxy=None if target is None else target.tolist(),
                      region=used_region, fallback_reason=fallback)
        records.append(result)
    return records


def save_palette_preview(path, records):
    """Save RGB swatches with proportions, one row per extracted palette."""
    cell_width, row_height = 180, 90
    preview = Image.new("RGB", (cell_width * len(records[0]["hex"]), row_height * len(records)), "white")
    draw = ImageDraw.Draw(preview)
    for row, record in enumerate(records):
        for col, (color, hex_value, proportion) in enumerate(
            zip(record["base_colors_rgb8"], record["hex"], record["proportions"])
        ):
            x, y = col * cell_width, row * row_height
            draw.rectangle((x, y, x + cell_width - 1, y + 54), fill=tuple(color))
            draw.text((x + 6, y + 59), f"{hex_value}  {proportion:.1%}", fill="black")
            draw.text((x + 6, y + 73), f"RGB {tuple(color)}", fill="black")
    preview.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True, help="one image or a directory (searched recursively)")
    parser.add_argument("--labels", type=Path, help="YOLO label file or matching directory tree; required for background/ring")
    parser.add_argument("--region", choices=("image", "background", "ring"), default="image")
    parser.add_argument("--ring-scale", type=float, default=2.0, help="multiply person-box width and height by this factor")
    parser.add_argument("--person-class", type=int, default=0)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-samples", type=int, default=50000)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "outputs")
    args = parser.parse_args()
    if args.region != "image" and args.labels is None:
        parser.error("--labels is required for --region background/ring")
    if args.k < 1 or args.max_samples < args.k or args.person_class < 0 or not 0 <= args.seed <= 2**32 - 1:
        parser.error("require k >= 1, max-samples >= k, person-class >= 0, and seed in 0..2**32-1")
    if args.region == "ring" and (not np.isfinite(args.ring_scale) or args.ring_scale <= 1):
        parser.error("--ring-scale must be greater than one")
    source = args.images.resolve(strict=True)
    extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
    paths = [source] if source.is_file() else sorted(p for p in source.rglob("*") if p.suffix.lower() in extensions)
    if not paths:
        parser.error("no input images found")
    args.output.mkdir(parents=True, exist_ok=True)
    summaries, image_entries = [], []
    for index, path in enumerate(paths):
        relative = Path(path.name) if source.is_file() else path.relative_to(source)
        label = None
        if args.region != "image":
            label = args.labels if args.labels.is_file() and source.is_file() else args.labels / relative.with_suffix(".txt")
        with Image.open(path) as opened:
            image = np.asarray(opened.convert("RGB"))
        boxes = None if label is None else read_person_boxes(label, image.shape[1], image.shape[0], args.person_class)
        records = extract_image_palettes(image, boxes, args.region, args.ring_scale,
                                         k=args.k, seed=args.seed, max_samples=args.max_samples)
        result_path = args.output / relative.with_suffix(relative.suffix + ".json")
        result_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {"image": str(path), "image_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                 "image_size_wh": [image.shape[1], image.shape[0]], "person_boxes": 0 if boxes is None else len(boxes),
                 "labels": None if label is None else str(label.resolve()),
                 "labels_sha256": None if label is None else hashlib.sha256(label.read_bytes()).hexdigest(),
                 "palettes": records}
        result_path.write_text(json.dumps(entry, indent=2) + "\n")
        save_palette_preview(result_path.with_suffix(".png"), records)
        image_entries.append({"image": str(relative), "result": str(result_path.relative_to(args.output)),
                              "palettes": len(records)})
        for record in records:
            for color_index, (color, rgb8, proportion, count) in enumerate(
                zip(record["base_colors_rgb"], record["base_colors_rgb8"], record["proportions"], record["counts"])
            ):
                summaries.append({"image": str(relative), "target_index": record["target_index"],
                                  "region": record["region"], "fallback_reason": record["fallback_reason"],
                                  "color_index": color_index, "r": color[0], "g": color[1], "b": color[2],
                                  "rgb8": str(rgb8), "proportion": proportion, "count": count,
                                  "selected_pixels": record["selected_pixels"], "sampled_pixels": record["sampled_pixels"],
                                  "effective_k": record["effective_k"], "seed": args.seed,
                                  "kmeans_ms": record["kmeans_ms"]})
        if (index + 1) % 20 == 0 or index + 1 == len(paths):
            print(f"{index + 1}/{len(paths)} images, {sum(e['palettes'] for e in image_entries)} palettes", flush=True)
    with (args.output / "base_colors.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    manifest = {"protocol": {"color_space": "RGB 0..255", "preprocessing": "native RGB; no resize or padding",
                             "requested_region": args.region, "exclude": "all GT person boxes for background/ring",
                             "ring_scale": args.ring_scale, "person_class": args.person_class,
                             "k": args.k, "seed": args.seed, "max_samples": args.max_samples,
                             "kmeans": "sklearn KMeans, k-means++, n_init=10, max_iter=300, lloyd, one thread",
                             "ordering": "descending full-mask occupancy, then ascending RGB",
                             "degenerate_palette": "repeat dominant centroid with zero occupancy if sample has < K colors",
                             "empty_ring": "full person-free background fallback, recorded per target"},
                "images": image_entries, "image_count": len(paths),
                "palette_count": sum(e["palettes"] for e in image_entries),
                "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "versions": {"numpy": np.__version__, "sklearn": __import__("sklearn").__version__}}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Saved to {args.output.resolve()}")


if __name__ == "__main__":
    main()
