"""Command line: `grounded-rag ingest <folder>` and `grounded-rag ask "<question>"`."""

from __future__ import annotations

import argparse
from pathlib import Path

from grounded_rag.config import get_settings
from grounded_rag.pipeline import RagPipeline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="grounded-rag")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="index a folder of .md, .txt and .pdf files")
    ingest.add_argument("folder", type=Path)
    ingest.add_argument("--reset", action="store_true", help="drop the index before ingesting")

    ask = sub.add_parser("ask", help="ask a question against the index")
    ask.add_argument("question")
    ask.add_argument("-k", type=int, default=None)

    args = parser.parse_args(argv)
    pipeline = RagPipeline(get_settings())

    if args.command == "ingest":
        report = pipeline.ingest(args.folder, reset=args.reset)
        print(f"Indexed {report.chunks} chunks from {report.documents} documents.")
        return 0

    result = pipeline.ask(args.question, args.k)
    print(result.answer)
    if result.sources:
        print("\nSources:")
        for hit in result.sources:
            print(f"  {hit.score:.2f}  {hit.source}  {hit.section}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
