"""Download the FastAPI tutorial docs (MIT licensed) used as the demo corpus.

The files are not committed to the repo. They are fetched from a pinned FastAPI
release so the eval set always runs against the same text.
"""

from __future__ import annotations

import argparse
import re
import sys
import urllib.request
from pathlib import Path

FASTAPI_REF = "0.143.3"
BASE = f"https://raw.githubusercontent.com/fastapi/fastapi/{FASTAPI_REF}/docs/en"


def tutorial_pages() -> list[str]:
    with urllib.request.urlopen(f"{BASE}/mkdocs.yml", timeout=30) as resp:
        mkdocs = resp.read().decode("utf-8")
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

    for page in pages:
        target = out / page
        target.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f"{BASE}/docs/{page}", timeout=30) as resp:
            target.write_bytes(resp.read())
        print(f"saved {target}")

    (out / "SOURCE.txt").write_text(
        f"FastAPI documentation, release {FASTAPI_REF}\n"
        "https://github.com/fastapi/fastapi (MIT License, Copyright (c) 2018 Sebastián Ramírez)\n",
        encoding="utf-8",
    )
    print(f"{len(pages)} pages from FastAPI {FASTAPI_REF}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
