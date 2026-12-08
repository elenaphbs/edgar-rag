# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

EdgarRAG: RAG over S&P 500 SEC filings (10-K/10-Q) with sec.gov citations (Text Fragments). FastAPI + vanilla JS, Weaviate hybrid search, tool-calling LLM (Claude or self-hosted Qwen). See README for setup and GCP/vLLM deployment.

## Running

- Always use `uv` (`uv run python ...`, `uv add ...`), never pip.
- Weaviate must be running before the app: `docker compose up -d weaviate`.
- Start the app from `backend/` (`cd backend && uv run uvicorn app:app --reload --port 8000`): `DATA_PATH` defaults to the relative path `../data/sec_filings`.
- The first start embeds every filing not yet in Weaviate (several minutes locally, hours on a CPU-only VM).
- `docker compose up -d --build` runs the whole system (Weaviate, app, vLLM serving Qwen3-30B-A3B) and needs an NVIDIA GPU. The app defaults to `LLM_PROVIDER=local` (OpenAI-compatible server, `LOCAL_LLM_BASE_URL`); `LLM_PROVIDER=anthropic` uses Claude, only the evaluation's reference. `LOG_LEVEL=DEBUG` logs every query, tool call and ranked search result.
- `scripts/download_filings.py` and `build_facts.py` identify to SEC as `DEFAULT_IDENTITY` (project author) unless `EDGAR_IDENTITY` is set.



- `uv run pytest`: unit tests, no network or API key.
- `uv run pytest -m integration`: needs Weaviate running.

## Code Quality

Needs `uv sync --group dev`.
- `./scripts/format.sh` MODIFIES files (isort, Black, then flake8, mypy).
- `./scripts/lint.sh` is read-only; exit code 0 = all checks pass.
