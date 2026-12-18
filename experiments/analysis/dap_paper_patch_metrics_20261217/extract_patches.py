"""Crop both DAP panels from the formal paper screenshot, without pixel edits."""
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parent
BOXES = {"dap_dog": (258, 972, 388, 1102), "dap_bicycle": (404, 972, 534, 1102)}
pdf = OUT / "DAP_CVPR2024.pdf"
page_path = OUT / "page2_300dpi.png"
source = json.loads((OUT / "DAP_CVPR2024.pdf.source.json").read_text())
with Image.open(page_path) as original:
    page = original.convert("RGB")
    crops = {}
    for method, box in BOXES.items():
        crop = page.crop(box)
        path = OUT / (method + ".png")
        crop.save(path)
        crops[method] = {"path": str(path), "box_xyxy_on_page": list(box), "size": list(crop.size),
                         "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    annotated = page.crop((230, 945, 1170, 1400))
    draw = ImageDraw.Draw(annotated)
    for method, box in BOXES.items():
        shifted = (box[0]-230, box[1]-945, box[2]-230-1, box[3]-945-1)
        draw.rectangle(shifted, outline="red", width=2)
    annotated.save(OUT / "figure3_crop_locations.png")
record = {"paper": "DAP: A Dynamic Adversarial Patch for Evading Person Detectors, CVPR 2024",
          "paper_url": source["url"], "paper_sha256": hashlib.sha256(pdf.read_bytes()).hexdigest(),
          "pdf_page": 2, "printed_page": 24596, "figure": "3(a)", "render_dpi": 300,
          "page_png": str(page_path), "page_png_sha256": hashlib.sha256(page_path.read_bytes()).hexdigest(),
          "crop_rule": "Both square DAP image panels; no captions/brackets; no color edits or pre-resize",
          "training_source": "not identified by the figure caption", "patches": crops}
(OUT / "crop_manifest.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
print(json.dumps(record, ensure_ascii=False, indent=2))
