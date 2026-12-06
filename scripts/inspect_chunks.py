"""
Data check: run the DocumentProcessor over every downloaded filing and report
the Items found, chunk counts and sizes, and whether each chunk's citation link
(Text Fragment) can actually be found in the filing text.

Usage (from the repo root):
    uv run python scripts/inspect_chunks.py            # summary per filing
    uv run python scripts/inspect_chunks.py --show GOOGL --limit 5   # sample chunks
"""

import argparse
import glob
import os
import re
import sys
from urllib.parse import unquote

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "backend"))

from citation import md_to_plain, text_fragment  # noqa: E402
from config import config  # noqa: E402
from document_processor import DocumentProcessor  # noqa: E402


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def fragment_found(fragment: str, plain_doc: str) -> bool:
    """True if the start (and end) anchors of '#:~:text=start,end' occur in the document"""
    if not fragment:
        return False
    anchors = [normalize(unquote(a)) for a in fragment[len("#:~:text="):].split(",")]
    pos = plain_doc.find(anchors[0])
    if pos < 0:
        return False
    return len(anchors) == 1 or plain_doc.find(anchors[1], pos) >= 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=os.path.join("data", "sec_filings"))
    parser.add_argument("--show", help="ticker whose sample chunks to print")
    parser.add_argument("--limit", type=int, default=3)
    args = parser.parse_args()

    processor = DocumentProcessor(config.CHUNK_SIZE, config.CHUNK_OVERLAP)
    files = sorted(glob.glob(os.path.join(args.data, "*", "*.md")))

    total_chunks = total_prose = total_tables = prose_ok = 0
    print(f"{'filing':<52} {'items':>5} {'chunks':>6} {'tables':>6} {'max_len':>7} {'cite_ok':>8}")
    for path in files:
        filing, chunks = processor.process_filing_document(path)
        plain_doc = normalize(md_to_plain(processor.read_file(path)))

        prose = [c for c in chunks if not c.is_table]
        tables = [c for c in chunks if c.is_table]
        ok = sum(fragment_found(text_fragment(c.raw_text), plain_doc) for c in prose)
        max_len = max((len(c.raw_text) for c in chunks), default=0)

        total_chunks += len(chunks)
        total_prose += len(prose)
        total_tables += len(tables)
        prose_ok += ok
        name = os.path.relpath(path, args.data)
        pct = f"{100 * ok / len(prose):.0f}%" if prose else "-"
        print(f"{name:<52} {len(filing.sections):>5} {len(chunks):>6} {len(tables):>6} {max_len:>7} {pct:>8}")
        if len(filing.sections) < 5:
            print(f"   ! few Items: {[s.item_number for s in filing.sections]}")

        if args.show and filing.ticker == args.show:
            for c in chunks[: args.limit]:
                print(f"\n--- chunk {c.chunk_index} Item {c.item_number} table={c.is_table}")
                print(c.content[:600])

    print(
        f"\nTOTAL: {len(files)} filings, {total_chunks} chunks "
        f"({total_prose} prose, {total_tables} tables); "
        f"prose citations found in text: {prose_ok}/{total_prose}"
    )


if __name__ == "__main__":
    main()
