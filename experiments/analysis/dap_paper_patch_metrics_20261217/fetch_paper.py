"""Fetch the DAP paper, retaining source URL and checksum."""
import hashlib
import json
from pathlib import Path
import subprocess
import time

import requests

OUT = Path(__file__).resolve().parent
SOURCES = [
    "https://openaccess.thecvf.com/content/CVPR2024/papers/Guesmi_DAP_A_Dynamic_Adversarial_Patch_for_Evading_Person_Detectors_CVPR_2024_paper.pdf",
    "https://arxiv.org/pdf/2305.11618v2",
]

errors = []
for url in SOURCES:
    temporary = OUT / "DAP.paper.part"
    started = time.monotonic()
    try:
        print("Fetching " + url, flush=True)
        with requests.get(url, stream=True, timeout=(15, 20), headers={"User-Agent": "Mozilla/5.0"}) as response:
            response.raise_for_status()
            size = 0
            last = started
            with temporary.open("wb") as stream:
                for block in response.iter_content(65536):
                    if block:
                        stream.write(block)
                        size += len(block)
                    if time.monotonic() - last > 10:
                        print(f"Received {size} bytes", flush=True)
                        last = time.monotonic()
                    if time.monotonic() - started > 100:
                        raise TimeoutError("Paper download exceeded 100 seconds")
            expected = response.headers.get("Content-Length")
            if expected and not response.headers.get("Content-Encoding"):
                assert size == int(expected), (size, expected)
        assert temporary.read_bytes().startswith(b"%PDF")
        pdf = OUT / "DAP.pdf"
        temporary.replace(pdf)
        subprocess.run(["pdftotext", "-layout", str(pdf), str(OUT / "DAP.txt")], check=True, capture_output=True)
        (OUT / "paper_source.json").write_text(json.dumps({"url": url, "final_url": response.url,
            "sha256": hashlib.sha256(pdf.read_bytes()).hexdigest(), "bytes": size,
            "version": "CVPR 2024 proceedings" if "thecvf.com" in url else "arXiv v2",
            "previous_download_errors": errors}, ensure_ascii=False, indent=2) + "\n")
        print("Paper ready: " + str(pdf), flush=True)
        break
    except Exception as exc:
        errors.append({"url": url, "error": str(exc)})
        print("Download failed: " + str(exc), flush=True)
else:
    (OUT / "download_errors.json").write_text(json.dumps(errors, ensure_ascii=False, indent=2) + "\n")
    raise SystemExit("Both PDF sources failed")
