# EdgarRAG

A Retrieval-Augmented Generation (RAG) system that answers questions about companies' SEC filings (annual reports on Form 10-K and quarterly reports on Form 10-Q). Every answer comes with **clickable citations**: each source opens the original filing on sec.gov and the browser scrolls to and highlights the cited passage.

**Live demo:** http://34.56.125.30:8000

## Overview

- **Data**: latest 10-K and 10-Q of the 30 largest S&P 500 companies (60 filings, 17,971 chunks), from SEC EDGAR
- **Retrieval**: Weaviate hybrid search (BM25 + `BAAI/bge-base-en-v1.5` embeddings); filings are chunked by section, tables are kept whole
- **LLM**: self-hosted **Qwen3-30B-A3B** (served by vLLM) with tool calling: the model decides how to search
- **Citations**: sec.gov links with a [Text Fragment](https://developer.mozilla.org/en-US/docs/Web/URI/Reference/Fragment/Text_fragments) that highlights the cited passage
- **Stack**: FastAPI backend, vanilla JavaScript frontend

## Run

Needs a Linux machine with an NVIDIA GPU with 24 GB of memory (e.g. an L4), [Docker](https://docs.docker.com/engine/install/) and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). The live demo runs this way on a GCP VM with one L4.

```bash
docker compose up -d --build
```

Then open `http://<machine address>:8000`.

The first start downloads the model and the filings and builds the search index, which can take an hour or more; `docker compose logs -f app` shows the progress. Later starts take a few minutes (loading the model).

## Evaluation

30 development questions (`evals/questions.json`) and 20 held-out test questions (`evals/test_questions.json`) with known answers. With the system running:

```bash
docker compose exec -w /app app uv run --no-sync python scripts/run_eval.py                                       # development set
docker compose exec -w /app app uv run --no-sync python scripts/run_eval.py --questions evals/test_questions.json  # test set
```

Results (per-question answers, sources and latencies in `evals/results/`):

| Model | Development set (30) | Test set (20) | Mean latency |
|---|---|---|---|
| **Qwen3-30B-A3B (deployed), 3 runs** | **30/30 in every run** | **19/20 in every run** | **3.4–3.9 s** |
| Claude Sonnet 5.5 (reference) | 30/30 | 20/20 | 5.7–6.7 s |

## Testing

```bash
uv run pytest                    # unit tests (no network, no API key needed)
uv run pytest -m integration     # needs Weaviate running
uv run pytest -m e2e             # frontend tests (run `uv run playwright install chromium` first)
```

## Project Structure

```
backend/
  app.py                FastAPI app: /api/query, /api/filings, /api/clear-session; serves frontend/
  config.py             Settings (LLM, embedding model, Weaviate, data path)
  document_processor.py Filing Markdown -> sections -> chunks
  vector_store.py       Weaviate collections and hybrid search
  search_tools.py       Tools for the LLM: search_filings, get_filing_outline, get_financial_metric
  financial_facts.py    Standard financial figures from SEC XBRL data
  ai_generator.py       LLM calls (OpenAI-compatible API for Qwen), up to 3 rounds of tool calls
  rag_system.py         Orchestrator: retrieval, evidence check, answer
  citation.py           sec.gov links with Text Fragments
  models.py, session_manager.py
  tests/
frontend/               index.html, script.js, style.css
scripts/                download_filings.py, build_facts.py, run_eval.py, eval_retrieval.py, inspect_chunks.py,
                        docker_start.sh (container entry point), format.sh, lint.sh
evals/                  questions.json, test_questions.json, results/
data/                   sec_filings/ (the 60 filings), manifest.csv (their SEC IDs), financial_facts.json
```

## Data Source and Credits

- Filings: U.S. Securities and Exchange Commission, [EDGAR](https://www.sec.gov/edgar), downloaded with [edgartools](https://github.com/dgunning/edgartools)
- S&P 500 constituents: [Wikipedia](https://en.wikipedia.org/wiki/List_of_S%26P_500_companies)
