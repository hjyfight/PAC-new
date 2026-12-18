"""CPU image-pair metrics under the frozen five-image pilot protocol."""
import math
import numpy as np
from skimage.metrics import structural_similarity

SSIM_ARGS = dict(data_range=1.0, channel_axis=-1, win_size=11,
                 gaussian_weights=True, sigma=1.5, use_sample_covariance=False,
                 K1=0.01, K2=0.03)


def crop(array, box):
    x0, y0, x1, y1 = box
    return array[y0:y1, x0:x1]


def measure(reference, candidate):
    reference, candidate = reference.astype(np.float64), candidate.astype(np.float64)
    assert reference.shape == candidate.shape and min(reference.shape[:2]) >= 11
    mse = float(np.mean((reference - candidate) ** 2))
    psnr = -10 * math.log10(mse) if mse else float("inf")
    ssim = float(structural_similarity(reference, candidate, **SSIM_ARGS))
    return {"psnr_db": psnr, "ssim": ssim, "mse": mse}


def measure_image(payload):
    reference, candidates, methods, content_box, boxes, valid_ids = payload
    image_rows, person_rows = [], []
    for method, candidate in zip(methods, candidates):
        for region, box in [("full_canvas_640", None), ("content_rect", content_box)]:
            values = measure(reference, candidate) if box is None else measure(crop(reference, box), crop(candidate, box))
            image_rows.append({"method": method, "region": region, "roi_count": 0, **values})
        local = []
        for j in valid_ids:
            values = measure(crop(reference, boxes[j]), crop(candidate, boxes[j]))
            local.append(values)
            person_rows.append({"method": method, "person_index": j, "roi_xyxy": boxes[j], **values})
        assert local, "An image has no eligible person ROI"
        image_rows.append({"method": method, "region": "person_roi_per_image", "roi_count": len(local),
                           **{k: float(np.mean([v[k] for v in local])) for k in ["psnr_db", "ssim", "mse"]}})
    return image_rows, person_rows
