"""Download the FastAPI tutorial docs (MIT licensed) used as the demo corpus.

The files are not committed to the repo. They are fetched from a pinned FastAPI
release so the eval set always runs against the same text. The code examples the
pages include ("{* ../../docs_src/x.py *}") are downloaded too, so the chunks
contain the code and not only the explanation around it.
"""

from __future__ import annotations

import argparse
import re
import sys
import urllib.request
from pathlib import Path

FASTAPI_REF = "0.143.3"
REPO = f"https://raw.githubusercontent.com/fastapi/fastapi/{FASTAPI_REF}"
BASE = f"{REPO}/docs/en"

# Only plain relative paths inside docs_src/ are accepted, so a page can never make us write elsewhere.
_SNIPPET = re.compile(r"^\{\*\s*(?:\.\./)+(docs_src/[\w/\-]+\.py)\s", re.M)


def download(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=30) as resp:
        data: bytes = resp.read()
    return data


def snippet_paths(markdown: str) -> set[str]:
    return set(_SNIPPET.findall(markdown))


def tutorial_pages() -> list[str]:
    mkdocs = download(f"{BASE}/mkdocs.yml").decode("utf-8")
    pages = re.findall(r"^\s*-\s*(tutorial/[\w/\-]+\.md)\s*$", mkdocs, flags=re.M)
    return list(dict.fromkeys(pages))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/raw/fastapi", help="output folder")
    args = parser.parse_args()

    out = Path(args.out)
    pages = tutorial_pages()
    if not pages:
        print("No tutorial pages found in mkdocs.yml", file=sys.stderr)
        return 1

    includes: set[str] = set()
    for page in pages:
        target = out / page
        target.parent.mkdir(parents=True, exist_ok=True)
        body = download(f"{BASE}/docs/{page}")
        target.write_bytes(body)
        includes.update(snippet_paths(body.decode("utf-8")))
        print(f"saved {target}")

    for rel in sorted(includes):
        target = out / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(download(f"{REPO}/{rel}"))

    (out / "SOURCE.txt").write_text(
        f"FastAPI documentation, release {FASTAPI_REF}\n"
        "https://github.com/fastapi/fastapi (MIT License, Copyright (c) 2018 Sebastián Ramírez)\n",
        encoding="utf-8",
    )
    print(f"{len(pages)} pages and {len(includes)} code examples from FastAPI {FASTAPI_REF}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
