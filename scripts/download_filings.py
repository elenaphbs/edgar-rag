"""
Download S&P 500 companies' latest 10-K (most recent fiscal year) + latest 10-Q from SEC EDGAR,
saved as Markdown + metadata JSON, ready for a RAG pipeline.

Usage:
    export EDGAR_IDENTITY="Your Name your_email@example.com"   # optional: defaults to DEFAULT_IDENTITY
    uv run python scripts/download_filings.py --manifest data/manifest.csv   # the 60 filings of the evaluation
    uv run python scripts/download_filings.py            # top 10 by market cap (default), latest filings
    uv run python scripts/download_filings.py --top 0    # all companies

The manifest (one row per filing, by accession number) pins the corpus: the other modes take
each company's latest filings, which change over time. Write it from the downloaded filings
with --write-manifest.

Output layout:
    data/sec_filings/<TICKER>/<FORM>_<PERIOD>_<ACCESSION>.md
    data/sec_filings/<TICKER>/<FORM>_<PERIOD>_<ACCESSION>.json   (metadata)
    data/sec_filings/sp500_constituents.csv
    data/sec_filings/failures.csv
Re-running skips files that already exist, so you can stop and resume anytime.
"""

import argparse
import csv
import json
import os
import time
from datetime import date, timedelta
from concurrent.futures import ThreadPoolExecutor
from io import StringIO
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm
from edgar import Company, get_by_accession_number, set_identity

OUT = Path("data/sec_filings")
# SEC requires automated clients to identify themselves (name + email). The project author's
# identity is the default so the corpus can be downloaded without setup; EDGAR_IDENTITY overrides it.
DEFAULT_IDENTITY = "Yanyan Wang yanyan3.wang@gmail.com"
WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"


def get_sp500() -> pd.DataFrame:
    """Current S&P 500 constituents (ticker, name, sector, CIK) from Wikipedia."""
    html = requests.get(WIKI_URL, headers={"User-Agent": "Mozilla/5.0 (research script)"}, timeout=30).text
    df = pd.read_html(StringIO(html))[0]
    df = df.rename(columns={"Symbol": "ticker", "Security": "name",
                            "GICS Sector": "sector", "GICS Sub-Industry": "sub_industry", "CIK": "cik"})
    return df[["ticker", "name", "sector", "sub_industry", "cik"]]


def top_by_market_cap(sp: pd.DataFrame, n: int) -> pd.DataFrame:
    """Rank constituents by current market cap (Yahoo Finance) and keep the top n companies.
    Dual share classes (GOOGL/GOOG, FOXA/FOX, ...) share a CIK, so dedupe by CIK."""
    import yfinance as yf

    def mcap(ticker):
        try:
            return yf.Ticker(ticker.replace(".", "-")).fast_info["marketCap"]
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=16) as ex:
        caps = list(tqdm(ex.map(mcap, sp["ticker"]), total=len(sp), desc="market caps"))
    sp = sp.assign(market_cap=caps).dropna(subset=["market_cap"])
    sp = sp.sort_values("market_cap", ascending=False).drop_duplicates("cik")
    return sp.head(n).reset_index(drop=True)


def save_filing(filing, ticker: str, row: dict) -> bool:
    form = filing.form
    period = str(getattr(filing, "period_of_report", "") or filing.filing_date)
    acc = filing.accession_no
    stem = OUT / ticker / f"{form.replace('/', '-')}_{period}_{acc}"
    md_path, meta_path = stem.with_suffix(".md"), stem.with_suffix(".json")
    if md_path.exists() and meta_path.exists():
        return False  # already downloaded

    md_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        text = filing.markdown()
    except Exception:
        text = filing.text()  # fallback to plain text
    md_path.write_text(text or "", encoding="utf-8")

    meta = {
        "ticker": ticker,
        "company": row["name"],
        "cik": int(row["cik"]),
        "sector": row["sector"],
        "sub_industry": row["sub_industry"],
        "form": form,
        "period_of_report": period,
        "filing_date": str(filing.filing_date),
        "accession_no": acc,
        "url": getattr(filing, "filing_url", None) or getattr(filing, "homepage_url", None),
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return True


def process_company(row: dict, n_10k: int, n_10q: int, since: date):
    ticker = row["ticker"].replace(".", "-")  # BRK.B -> BRK-B for folder names
    company = Company(int(row["cik"]))       # look up by CIK, avoids ticker ambiguity

    def recent(form, n):
        fs = company.get_filings(form=form, amendments=False)  # newest first; skip 10-K/A, 10-Q/A
        picked = []
        for f in fs:
            if f.filing_date < since:
                break
            picked.append(f)
            if len(picked) >= n:
                break
        return picked

    filings = recent("10-K", n_10k) + recent("10-Q", n_10q)
    for f in filings:
        save_filing(f, ticker, row)
        time.sleep(0.15)  # stay well under SEC's 10 requests/second
    return len(filings)


MANIFEST_FIELDS = ["ticker", "company", "cik", "sector", "sub_industry", "accession_no"]


def write_manifest(path: Path) -> int:
    """Write one row per downloaded filing (from its metadata JSON) to the manifest CSV"""
    rows = []
    for meta_path in sorted(OUT.glob("*/*.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        rows.append({field: meta[field] for field in MANIFEST_FIELDS})
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def download_manifest(path: Path) -> list:
    """Download exactly the filings listed in the manifest, by accession number"""
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    failures = []
    for row in tqdm(rows, desc="filings"):
        # save_filing expects the S&P 500 table's column names
        info = {"name": row["company"], "cik": row["cik"], "sector": row["sector"],
                "sub_industry": row["sub_industry"]}
        try:
            filing = get_by_accession_number(row["accession_no"])
            if filing is None:
                raise ValueError("accession number not found")
            save_filing(filing, row["ticker"], info)
        except Exception as e:
            failures.append({"ticker": row["ticker"], "accession_no": row["accession_no"], "error": repr(e)})
            tqdm.write(f"[fail] {row['ticker']} {row['accession_no']}: {e}")
        time.sleep(0.15)  # stay well under SEC's 10 requests/second
    return failures


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=10, help="only the N largest companies by market cap (0 = all)")
    ap.add_argument("--limit", type=int, default=None, help="only first N companies (for testing)")
    ap.add_argument("--n-10k", type=int, default=1, help="number of annual reports (1 = latest fiscal year)")
    ap.add_argument("--n-10q", type=int, default=1, help="number of quarterly reports (1 = latest interim, 0 = none)")
    ap.add_argument("--years-back", type=int, default=2, help="ignore filings older than this")
    ap.add_argument("--manifest", type=Path, help="download exactly the filings listed in this CSV")
    ap.add_argument("--write-manifest", type=Path, help="write the downloaded filings to this CSV and exit")
    ap.add_argument("--out", type=Path, default=OUT, help="output folder (default: data/sec_filings)")
    args = ap.parse_args()

    OUT = args.out
    if args.write_manifest:
        print(f"Wrote {write_manifest(args.write_manifest)} filings to {args.write_manifest}")
        return

    set_identity(os.environ.get("EDGAR_IDENTITY") or DEFAULT_IDENTITY)

    OUT.mkdir(parents=True, exist_ok=True)
    if args.manifest:
        failures = download_manifest(args.manifest)
        if failures:
            pd.DataFrame(failures).to_csv(OUT / "failures.csv", index=False)
            raise SystemExit(f"{len(failures)} filings failed; see {OUT/'failures.csv'} and re-run to retry.")
        print("Done.")
        return

    sp = get_sp500()
    sp.to_csv(OUT / "sp500_constituents.csv", index=False)
    if args.top:
        sp = top_by_market_cap(sp, args.top)
        sp.to_csv(OUT / f"top{args.top}_by_market_cap.csv", index=False)
        print("Top by market cap:\n" + sp[["ticker", "name", "market_cap"]].to_string(index=False))
    if args.limit:
        sp = sp.head(args.limit)

    since = date.today() - timedelta(days=365 * args.years_back)
    failures = []
    for row in tqdm(sp.to_dict("records"), desc="companies"):
        try:
            process_company(row, args.n_10k, args.n_10q, since)
        except Exception as e:
            failures.append({"ticker": row["ticker"], "error": repr(e)})
            tqdm.write(f"[fail] {row['ticker']}: {e}")

    if failures:
        pd.DataFrame(failures).to_csv(OUT / "failures.csv", index=False)
        print(f"{len(failures)} companies failed; see {OUT/'failures.csv'} and re-run to retry.")
    print("Done.")


if __name__ == "__main__":
    main()
