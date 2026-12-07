"""
Build data/financial_facts.json: standard financial figures (backend/financial_facts.py
METRICS) of the filings in the knowledge base, from SEC's XBRL company facts, each
linked to the table chunk that prints it (for the citation link).

    export EDGAR_IDENTITY="Name email"      # SEC requires it, as for download_filings.py
    uv run python scripts/build_facts.py            # download (cached) and build
    uv run python scripts/build_facts.py --report   # plus: coverage of the evaluation's figures

Company facts are cached in data/xbrl/<TICKER>_<CIK>.json; delete a file to download it again.
"""

import argparse
import glob
import json
import os
import sys
import time
import urllib.request
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(ROOT, "backend"))
sys.path.append(os.path.join(ROOT, "scripts"))

from citation import md_to_plain  # noqa: E402
from config import config  # noqa: E402
from document_processor import DocumentProcessor  # noqa: E402
from financial_facts import (FinancialFactStore, extract_facts, format_fact,  # noqa: E402
                             pick_chunk, table_values, value_fragment, value_positions)

DATA = os.path.join(ROOT, "data")
FILINGS = os.path.join(DATA, "sec_filings")
FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"


def filer_cik(meta: dict) -> int:
    """CIK that filed this filing, from its URL (.../edgar/data/<CIK>/...). It can differ
    from the company's current CIK: ExxonMobil's FY2025 10-K was filed under its old CIK."""
    return int(meta["url"].split("/edgar/data/")[1].split("/")[0])


def company_facts(ticker: str, cik: int) -> dict:
    """Company facts JSON, downloaded once and cached"""
    path = os.path.join(DATA, "xbrl", f"{ticker}_{cik}.json")
    if not os.path.exists(path):
        identity = os.environ.get("EDGAR_IDENTITY")
        if not identity:
            raise SystemExit('Set EDGAR_IDENTITY first, e.g. export EDGAR_IDENTITY="Your Name you@example.com"')
        request = urllib.request.Request(FACTS_URL.format(cik=cik), headers={"User-Agent": identity})
        with urllib.request.urlopen(request, timeout=60) as response:
            body = response.read()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(body)
        time.sleep(0.2)  # SEC allows at most 10 requests per second
    with open(path) as f:
        return json.load(f)


def build(audit: bool = False) -> list:
    """Fact records with a citation that highlights the figure as printed in the filing.
    With audit: for each highlighted figure, is its first occurrence (the one a browser
    highlights) inside the table pick_chunk links it to?"""
    processor = DocumentProcessor(config.CHUNK_SIZE, config.CHUNK_OVERLAP)
    records, stats, elsewhere = [], Counter(), []
    for meta_path in sorted(glob.glob(os.path.join(FILINGS, "*", "*.json"))):
        with open(meta_path) as f:
            meta = json.load(f)
        md_path = meta_path[: -len(".json")] + ".md"
        with open(md_path) as f:
            doc = md_to_plain(f.read())
        facts = extract_facts(company_facts(meta["ticker"], filer_cik(meta)), meta["accession_no"])
        _, chunks = processor.process_filing_document(md_path)
        label = f"{meta['company']} {meta['form']} ({meta['period_of_report']}) (table)"
        for fact in facts:
            fragment = value_fragment(fact, doc)
            chunk = pick_chunk(table_values(fact), chunks)
            citation = {"label": label, "url": meta["url"] + fragment, "linked": chunk is not None}
            records.append({"ticker": meta["ticker"], "company": meta["company"], "form": meta["form"],
                            "period_of_report": meta["period_of_report"], "accession": meta["accession_no"],
                            **fact, "citation": citation})
            if audit:
                where = _first_occurrence(fact, doc, chunk)
                stats[where] += 1
                if where.startswith("elsewhere") and len(elsewhere) < 12:
                    elsewhere.append(f"{meta['ticker']} {meta['form']} {fact['metric']} {fact['end']}: "
                                     f"{_line_at(doc, fact)}")
        print(f"{meta['ticker']:<6} {meta['form']:<5} {meta['period_of_report']}  {len(facts):>3} facts")
    if audit:
        print(f"\nWhere the browser highlights each figure ({len(records)} facts):")
        for key, n in stats.most_common():
            print(f"  {key:<55}{n}")
        print("\nExamples highlighted elsewhere (the line of the first occurrence):")
        for e in elsewhere:
            print("  " + e)
    return records


def _first_match(fact: dict, doc: str):
    """(printed figure, position of its first occurrence) or None"""
    for number in table_values(fact):
        positions = value_positions(number, doc)
        if positions:
            return number, positions[0]
    return None


def _first_occurrence(fact: dict, doc: str, chunk) -> str:
    match = _first_match(fact, doc)
    if not match:
        return "no highlight (figure not printed)"
    if chunk is None:
        return "elsewhere (no table linked)"
    table_rows = [line for line in md_to_plain(chunk.raw_text).splitlines() if line.startswith("|")]
    start = doc.find(table_rows[0]) if table_rows else -1
    end = doc.find(table_rows[-1], start) + len(table_rows[-1]) if start >= 0 else -1
    if start <= match[1] < end:
        return "in the linked table"
    return "elsewhere (another table or text, same figure)"


def _line_at(doc: str, fact: dict) -> str:
    number, pos = _first_match(fact, doc)
    line = doc[doc.rfind("\n", 0, pos) + 1: doc.find("\n", pos)]
    return " ".join(line.split())[:110]


def report(store: FinancialFactStore):
    """For each company-figure pair of the evaluation (as in eval_retrieval.py): is the
    expected figure the latest revenue fact, and is it highlighted?"""
    from eval_retrieval import load_pairs
    from run_eval import fact_present

    found = 0
    pairs = load_pairs()
    print(f"\n{'pair':<16}{'expected':>10}  result")
    for qid, _, ticker, expected in pairs:
        form = "10-Q" if qid.startswith("qtr") else "10-K"
        facts = store.lookup(ticker, "revenue", form_type=form)
        line = format_fact(facts[0]) if facts else "no fact"
        ok = bool(facts) and fact_present(expected, line)
        found += ok
        mark = "OK " if ok else "BAD"
        link = "" if not facts else ("  [highlight]" if "#:~:text=" in facts[0]["citation"]["url"] else "  [no highlight]")
        print(f"{qid + '/' + ticker:<16}{expected:>10}  {mark} {line[:90]}{link}")
    print(f"\nExpected figure found: {found}/{len(pairs)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", action="store_true", help="coverage of the evaluation's figures")
    parser.add_argument("--audit", action="store_true", help="where the citation highlights each figure")
    args = parser.parse_args()
    records = build(audit=args.audit)
    path = os.path.join(DATA, "financial_facts.json")
    with open(path, "w") as f:
        json.dump(records, f, indent=1)
    print(f"\nSaved {len(records)} facts to {path}")
    if args.report:
        report(FinancialFactStore(records))


if __name__ == "__main__":
    main()
