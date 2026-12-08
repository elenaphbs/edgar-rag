#!/bin/sh
# Container entry point: on the first start, download the filings listed in the manifest from
# SEC EDGAR and build the financial facts from SEC's XBRL data; then start the app, which chunks
# and embeds every filing not yet in Weaviate. Later starts reuse the downloaded data (volume).
set -e
cd /app

# Written only when the download finished, so an interrupted download resumes on the next start
DONE=data/.download_complete
if [ ! -f "$DONE" ]; then
    if [ -z "$EDGAR_IDENTITY" ]; then
        echo 'EDGAR_IDENTITY is not set. SEC EDGAR requires a name and email to download filings:' >&2
        echo 'add EDGAR_IDENTITY="Your Name your_email@example.com" to .env and start again.' >&2
        exit 1
    fi
    echo "Downloading the filings listed in manifest.csv from SEC EDGAR..."
    uv run --no-sync python scripts/download_filings.py --manifest manifest.csv
    echo "Building financial facts from SEC XBRL data..."
    uv run --no-sync python scripts/build_facts.py
    touch "$DONE"
fi

cd backend
exec uv run --no-sync uvicorn app:app --host 0.0.0.0 --port 8000
