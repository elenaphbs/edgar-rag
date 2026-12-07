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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(ROOT, "backend"))
sys.path.append(os.path.join(ROOT, "scripts"))

from citation import cite  # noqa: E402
from config import config  # noqa: E402
from document_processor import DocumentProcessor  # noqa: E402
from financial_facts import (FinancialFactStore, extract_facts, format_fact,  # noqa: E402
                             pick_chunk, table_values)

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


def build() -> list:
    processor = DocumentProcessor(config.CHUNK_SIZE, config.CHUNK_OVERLAP)
    records = []
    for meta_path in sorted(glob.glob(os.path.join(FILINGS, "*", "*.json"))):
        with open(meta_path) as f:
            meta = json.load(f)
        facts = extract_facts(company_facts(meta["ticker"], filer_cik(meta)), meta["accession_no"])
        _, chunks = processor.process_filing_document(meta_path[: -len(".json")] + ".md")
        linked = 0
        for fact in facts:
            chunk = pick_chunk(table_values(fact), chunks)
            if chunk:
                citation = cite({"text": chunk.raw_text, "url": meta["url"], "company": meta["company"],
                                 "form": meta["form"], "period_of_report": meta["period_of_report"],
                                 "section": f"Item {chunk.item_number}" if chunk.item_number else None})
                citation = {"label": citation["label"] + " (table)", "url": citation["url"], "linked": True}
                linked += 1
            else:  # figure not found in a table: link the filing without a highlight
                citation = {"label": f"{meta['company']} {meta['form']} ({meta['period_of_report']})",
                            "url": meta["url"], "linked": False}
            records.append({"ticker": meta["ticker"], "company": meta["company"], "form": meta["form"],
                            "period_of_report": meta["period_of_report"], "accession": meta["accession_no"],
                            **fact, "citation": citation})
        print(f"{meta['ticker']:<6} {meta['form']:<5} {meta['period_of_report']}  "
              f"{len(facts):>3} facts, {linked:>3} linked to a table")
    return records


def report(store: FinancialFactStore):
    """For each company-figure pair of the evaluation (as in eval_retrieval.py): is the
    expected figure the latest revenue fact, and is it linked to a table?"""
    from eval_retrieval import load_pairs
    from run_eval import fact_present

    found = linked = 0
    pairs = load_pairs()
    print(f"\n{'pair':<16}{'expected':>10}  result")
    for qid, _, ticker, expected in pairs:
        form = "10-Q" if qid.startswith("qtr") else "10-K"
        facts = store.lookup(ticker, "revenue", form_type=form)
        line = format_fact(facts[0]) if facts else "no fact"
        ok = bool(facts) and fact_present(expected, line)
        found += ok
        linked += ok and facts[0]["citation"]["linked"]
        mark = "OK " if ok else "BAD"
        link = "" if not facts else ("  [table]" if facts[0]["citation"]["linked"] else "  [no table]")
        print(f"{qid + '/' + ticker:<16}{expected:>10}  {mark} {line[:90]}{link}")
    print(f"\nExpected figure found: {found}/{len(pairs)}; of those linked to a table: {linked}/{found}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", action="store_true", help="coverage of the evaluation's figures")
    args = parser.parse_args()
    records = build()
    path = os.path.join(DATA, "financial_facts.json")
    with open(path, "w") as f:
        json.dump(records, f, indent=1)
    print(f"\nSaved {len(records)} facts to {path}")
    if args.report:
        report(FinancialFactStore(records))


if __name__ == "__main__":
    main()
