import html
from pathlib import Path
import re
import sys

root = Path(__file__).resolve().parent / "evidence"
for name in sys.argv[1:]:
    path = root / (name + ".html")
    if not path.exists():
        print(name, "not yet downloaded")
        continue
    print("SOURCE", name)
    source = path.read_text()
    for entry in re.split(r'<li class="arxiv-result">', source)[1:]:
        title = re.search(r'<p class="title[^\"]*">(.*?)</p>', entry, re.S)
        link = re.search(r'https://arxiv.org/abs/[^\"\s]+', entry)
        abstract = re.search(r'<span class="abstract-full[^\"]*"[^>]*>(.*?)</span>', entry, re.S)
        if title:
            clean = lambda text: re.sub(r"\s+", " ", html.unescape(re.sub("<[^>]+>", " ", text))).strip()
            print(clean(title.group(1)), link.group(0) if link else "")
            if abstract:
                text = clean(abstract.group(1))
                if any(word in clean(title.group(1)).lower() for word in ["attack", "adversarial", "camou", "patch"]):
                    print(text[:1600])
