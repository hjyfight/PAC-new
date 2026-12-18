"""Download public research sources and retain searchable evidence locally."""
import concurrent.futures
import hashlib
import html
import http.client
import json
from pathlib import Path
import re
import subprocess
import sys
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "evidence"


def fetch(item):
    name, url = item
    EVIDENCE.mkdir(exist_ok=True)
    record = {"name": name, "url": url}
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=25) as response:
            try:
                raw = response.read()
            except http.client.IncompleteRead as exc:
                raw = exc.partial
                record["incomplete_download"] = True
            record.update(final_url=response.url, content_type=response.headers.get("Content-Type", ""))
        record.update(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
        if raw.startswith(b"%PDF"):
            pdf = EVIDENCE / (name + ".pdf")
            pdf.write_bytes(raw)
            target = EVIDENCE / (name + ".txt")
            conversion = subprocess.run(["pdftotext", "-layout", str(pdf), str(target)], capture_output=True)
            if conversion.returncode:
                record["pdf_conversion_error"] = conversion.stderr.decode("utf-8", "replace")[:500]
                if not target.exists():
                    raise RuntimeError(record["pdf_conversion_error"])
            text = target.read_text(errors="replace")
        else:
            source = raw.decode("utf-8", "replace")
            (EVIDENCE / (name + ".html")).write_text(source)
            title = re.search(r"<title[^>]*>(.*?)</title>", source, re.S | re.I)
            record["title"] = html.unescape(re.sub("<[^>]+>", " ", title.group(1))) if title else ""
            cleaned = re.sub(r"<(script|style)\b[^>]*>.*?</\1>", " ", source, flags=re.S | re.I)
            text = html.unescape(re.sub("<[^>]+>", " ", cleaned))
            text = re.sub(r"\s+", " ", text)
            (EVIDENCE / (name + ".txt")).write_text(text)
            links = re.findall(r"href=[\"']([^\"']+)", source)
            record["paper_links"] = list(dict.fromkeys(urllib.parse.urljoin(url, html.unescape(x)) for x in links if any(term in x.lower() for term in [".pdf", "arxiv", "openaccess", "doi.org"])))[:60]
        matches = list(re.finditer(r"\b(?:PSNR|SSIM|LPIPS)\b", text, re.I))
        record["metric_counts"] = {metric: len(re.findall(r"\b" + metric + r"\b", text, re.I)) for metric in ["PSNR", "SSIM", "LPIPS"]}
        record["metric_context"] = [text[max(0, match.start() - 450):match.end() + 800] for match in matches[:18]]
        if name.startswith("search_"):
            record["search_text"] = text[:26000]
    except Exception as exc:
        record["error"] = str(exc)
    (EVIDENCE / (name + ".json")).write_text(json.dumps(record, ensure_ascii=False, indent=2))
    return record


if __name__ == "__main__":
    items = json.loads(Path(sys.argv[1]).read_text())
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        for result in pool.map(fetch, items):
            summary = {key: result[key] for key in ["name", "url", "title", "metric_counts", "paper_links", "error", "search_text"] if key in result}
            print(json.dumps(summary, ensure_ascii=False), flush=True)
