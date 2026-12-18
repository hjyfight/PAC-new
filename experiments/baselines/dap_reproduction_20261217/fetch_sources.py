#!/usr/bin/env python3
"""Archive public DAP source discovery evidence inside the project."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import time
import urllib.parse
import urllib.request

OUT = Path(__file__).resolve().parent / "evidence"
URLS = {
    "github_title": "https://api.github.com/search/repositories?" + urllib.parse.urlencode({"q": '"Dynamic Adversarial Patch"', "per_page": 10}),
    "github_arxiv": "https://api.github.com/search/repositories?" + urllib.parse.urlencode({"q": '"2305.11618" in:readme', "per_page": 10}),
    "github_dap_person": "https://api.github.com/search/repositories?" + urllib.parse.urlencode({"q": 'DAP person detectors', "per_page": 10}),
    "arxiv_abstract": "https://arxiv.org/abs/2305.11618",
    "cvpr_supplement": "https://openaccess.thecvf.com/content/CVPR2024/supplemental/Guesmi_DAP_A_Dynamic_CVPR_2024_supplemental.pdf",
}


def fetch(item):
    name, url = item
    record = {"name": name, "url": url}
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "DAP-reproduction-research"})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(request, timeout=20) as response:
                    raw = response.read()
                    record["http_status"] = response.status
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(1)
        suffix = ".pdf" if name == "cvpr_supplement" else ".json" if name.startswith("github") else ".html"
        target = OUT / (name + suffix)
        target.write_bytes(raw)
        record.update(path=str(target), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
        if name.startswith("github"):
            data = json.loads(raw)
            record.update(total_count=data.get("total_count"), items=[{k: repo.get(k) for k in ("full_name", "html_url", "description", "default_branch")} for repo in data.get("items", [])])
    except Exception as error:
        record["error"] = repr(error)
    (OUT / (name + ".source.json")).write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    return record


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        for result in pool.map(fetch, URLS.items()):
            print(json.dumps(result, ensure_ascii=False), flush=True)
