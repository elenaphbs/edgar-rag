"""
Download S&P 500 companies' latest 10-K (most recent fiscal year) + latest 10-Q from SEC EDGAR,
saved as Markdown + metadata JSON, ready for a RAG pipeline.

Setup (macOS):
    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    export EDGAR_IDENTITY="Elena Wang your_email@example.com"   # SEC requires name + email
    python download_sp500_filings.py            # top 10 by market cap (default)
    python download_sp500_filings.py --top 0    # all companies

Output layout:
    data/sec_filings/<TICKER>/<FORM>_<PERIOD>_<ACCESSION>.md
    data/sec_filings/<TICKER>/<FORM>_<PERIOD>_<ACCESSION>.json   (metadata)
    data/sec_filings/sp500_constituents.csv
    data/sec_filings/failures.csv
Re-running skips files that already exist, so you can stop and resume anytime.
"""

import argparse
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
from edgar import Company, set_identity

OUT = Path("data/sec_filings")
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=10, help="only the N largest companies by market cap (0 = all)")
    ap.add_argument("--limit", type=int, default=None, help="only first N companies (for testing)")
    ap.add_argument("--n-10k", type=int, default=1, help="number of annual reports (1 = latest fiscal year)")
    ap.add_argument("--n-10q", type=int, default=1, help="number of quarterly reports (1 = latest interim, 0 = none)")
    ap.add_argument("--years-back", type=int, default=2, help="ignore filings older than this")
    args = ap.parse_args()

    identity = os.environ.get("EDGAR_IDENTITY")
    if not identity:
        raise SystemExit('Set EDGAR_IDENTITY first, e.g. export EDGAR_IDENTITY="Your Name you@example.com"')
    set_identity(identity)

    OUT.mkdir(parents=True, exist_ok=True)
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
