# EdgarRAG

A Retrieval-Augmented Generation (RAG) system that answers questions about companies' SEC filings (annual reports on Form 10-K and quarterly reports on Form 10-Q). Every answer comes with **clickable citations**: each source opens the original filing on sec.gov and the browser scrolls to and highlights the cited passage.

Built with a FastAPI backend, a vanilla JavaScript frontend, a tool-calling LLM, and Weaviate hybrid search.

**Live demo:** http://34.56.125.30:8000 (Qwen3-8B on a GCP NVIDIA L4) · **Report:** [report/report.pdf](report/report.pdf)

## Overview

- **Data**: 10-K and 10-Q filings of S&P 500 companies, downloaded from SEC EDGAR as Markdown + metadata JSON (`data/sec_filings/<TICKER>/`)
- **Chunking**: filings are split by Item (Item 1 Business, Item 1A Risk Factors, Item 7 MD&A, ...); prose is packed by paragraph, tables are kept as separate chunks together with their title lines (e.g. "Consolidated Statements of Income", "(In millions)")
- **Embeddings**: `BAAI/bge-base-en-v1.5` (local, sentence-transformers)
- **Vector database**: Weaviate, hybrid search (vector + BM25 keyword) with company / form filters
- **LLM**: self-hosted **Qwen3-8B** with tool calling — the model decides when and how to search the filings. Served by vLLM on a GPU in deployment, by Ollama on a Mac for development (both OpenAI-compatible APIs). Claude (Anthropic API) is supported only as a comparison baseline for the evaluation
- **Citations**: sec.gov URL + [Text Fragment](https://developer.mozilla.org/en-US/docs/Web/URI/Reference/Fragment/Text_fragments) (`#:~:text=start,end`) that highlights the passage

## Prerequisites

- Python 3.13 or higher
- uv (Python package manager)
- Docker (for Weaviate)
- [Ollama](https://ollama.com) to run Qwen locally, or an NVIDIA GPU server with vLLM (see [Deploying on GCP](#deploying-on-gcp-with-a-gpu-vllm--qwen3-8b))
- Optional: an Anthropic API key, only to run the Claude baseline (see [Comparison baseline: Claude](#comparison-baseline-claude))

## Installation

1. **Install uv** (if not already installed)
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. **Install Python dependencies**
   ```bash
   uv sync
   ```
   Without uv: `pip install -r requirements.txt`

3. **Run Qwen locally** (on a Mac, Ollama uses the Apple GPU)
   ```bash
   brew install ollama && brew services start ollama
   ollama pull qwen3:8b
   ```

4. **Set up environment variables**

   Create a `.env` file in the root directory:
   ```bash
   cp .env.example .env
   ```
   It selects the self-hosted model:
   ```bash
   LLM_PROVIDER=local
   LOCAL_LLM_BASE_URL=http://localhost:11434/v1   # Ollama
   LOCAL_LLM_MODEL=qwen3:8b
   # LOCAL_LLM_REASONING_EFFORT=none              # turn off thinking: ~4x faster, more invented numbers
   ```
   Any OpenAI-compatible server works; on an NVIDIA GPU server, serve the model with vLLM instead (see [Deploying on GCP](#deploying-on-gcp-with-a-gpu-vllm--qwen3-8b)).

5. **Start Weaviate**
   ```bash
   docker compose up -d weaviate
   ```

## Data

The repository includes 60 filings (latest 10-K and 10-Q of the 30 largest S&P 500 companies by market cap), 17,971 chunks. To download more:

```bash
export EDGAR_IDENTITY="Your Name your_email@example.com"   # SEC requires name + email
uv run python scripts/download_filings.py --top 30         # top 30 by market cap (the included data)
uv run python scripts/download_filings.py --top 100        # top 100
uv run python scripts/download_filings.py --top 0          # all S&P 500 companies
```

New filings are loaded into Weaviate the next time the app starts (filings already loaded are skipped).

Check how the filings are chunked and whether every citation can be found in the filing text:

```bash
uv run python scripts/inspect_chunks.py
```

## Running the Application

### Quick Start

Use the provided shell script:
```bash
chmod +x run.sh
./run.sh
```

### Manual Start

```bash
cd backend
uv run uvicorn app:app --reload --port 8000
```

The first start embeds all filings (several minutes for the 60 included filings); later starts are instant.

The application will be available at:
- Web Interface: `http://localhost:8000`
- API Documentation: `http://localhost:8000/docs`

### Docker

```bash
docker compose up -d --build
```

Runs Weaviate and the app; the app is served on port 8000. The `data/` folder is mounted into the container. Inside the container `localhost` is the container itself, so to reach Ollama on the host set `LOCAL_LLM_BASE_URL=http://host.docker.internal:11434/v1` in `.env`.

### Deploying on GCP with a GPU (vLLM + Qwen3-8B)

`docker-compose.gpu.yml` adds a vLLM container that serves `Qwen/Qwen3-8B` (bf16, thinking off) with tool calling, and points the app at it. Everything runs on one VM; no external LLM API is used.

```bash
# 1. VM with one NVIDIA L4 (24 GB). Needs GPU quota ("GPUs (all regions)" >= 1).
gcloud compute instances create edgar-rag-vm --zone=us-central1-b \
  --machine-type=g2-standard-8 --accelerator=type=nvidia-l4,count=1 \
  --maintenance-policy=TERMINATE --boot-disk-size=150GB --boot-disk-type=pd-ssd \
  --image-family=common-cu129-ubuntu-2404-nvidia-580 --image-project=deeplearning-platform-release \
  --tags=edgar-rag
gcloud compute firewall-rules create allow-edgar-rag-8000 --allow=tcp:8000 --target-tags=edgar-rag

# 2. On the VM: Docker + NVIDIA Container Toolkit
#    (https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)

# 3. On the VM, in the repo:
echo "LLM_PROVIDER=local" > .env
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
```

The first start downloads the model (~16 GB) and embeds all filings. Embedding runs on the VM's CPU (the GPU is used by vLLM) at about 60 chunks/min, i.e. several hours for the full corpus. To skip it, copy an index built on another machine into the Weaviate volume:

```bash
# where the index exists (stop Weaviate first so the copy is consistent)
docker run --rm -v edgar-rag_weaviate_data:/data -v $PWD:/out alpine tar -czf /out/weaviate_data.tgz -C /data .
# on the VM, with the app and Weaviate stopped
docker run --rm -v edgar-rag_weaviate_data:/data -v $PWD:/in alpine sh -c "rm -rf /data/* && tar -xzf /in/weaviate_data.tgz -C /data"
```

Later starts reuse the cached model and the Weaviate volume. The app is then at `http://<VM external IP>:8000`.

Stop the VM when not in use (a stopped VM only pays for its disk and IP):

```bash
gcloud compute instances stop edgar-rag-vm --zone=us-central1-b
gcloud compute instances start edgar-rag-vm --zone=us-central1-b   # containers restart automatically
```

## Evaluation

`evals/questions.json` holds 28 questions with known answers (annual and quarterly figures, two-company comparisons, segment names, questions the filings cannot answer, general finance questions). `scripts/run_eval.py` runs them through the full pipeline with the configured LLM and scores the answers:

```bash
uv run python scripts/run_eval.py                                  # configured LLM (Qwen, per .env)
LLM_PROVIDER=anthropic uv run python scripts/run_eval.py           # Claude baseline (needs ANTHROPIC_API_KEY)
uv run python scripts/run_eval.py --compare evals/results/*.json   # comparison table
```

Results so far (details and error analysis in [evals/RESULTS.md](evals/RESULTS.md)):

| Model | Accuracy | Avg. latency |
|---|---|---|
| **Qwen3-8B bf16, no thinking (vLLM on L4, deployed)** | **22/28 (79%)** | **5.7 s** |
| Qwen3-8B, thinking (Ollama, M3 Pro) | 21/28 (75%) | 42.9 s |
| Qwen3-8B, no thinking | 21/28 (75%) | 10.7 s |
| Claude Sonnet 5.5 (API, baseline) | 27/28 (96%) | 3.6 s |

### Comparison baseline: Claude

The deployed app serves Qwen. To compare against a frontier model, the same pipeline (same retrieval and tools) can answer with Claude through the Anthropic API. Set in `.env`:

```bash
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=your-anthropic-api-key-here
# ANTHROPIC_MODEL=claude-sonnet-5-5   # default
```

or override per run as in the commands above.

## Testing

```bash
uv run pytest                    # unit tests (no network, no API key needed)
uv run pytest -m integration     # needs Weaviate running
uv run pytest -m e2e             # frontend tests with Playwright (run `uv run playwright install chromium` first)
```

## Project Structure

```
backend/
  app.py                FastAPI app: /api/query, /api/filings, /api/clear-session; serves frontend/
  config.py             Settings (LLM provider and models, chunk size, Weaviate, data path)
  models.py             Filing, Section, FilingChunk
  document_processor.py SEC Markdown -> Items -> chunks
  vector_store.py       Weaviate collections FilingCatalog / FilingContent, hybrid search
  search_tools.py       search_filings and get_filing_outline tools for the LLM
  ai_generator.py       AIGenerator (Claude) and LocalAIGenerator (Qwen etc. via an OpenAI-compatible API),
                        both with up to 2 rounds of tool calls
  session_manager.py    Conversation history
  rag_system.py         Orchestrator
  citation.py           Passage-level sec.gov links (Text Fragments)
  tests/
frontend/               index.html, script.js, style.css
scripts/                download_filings.py, inspect_chunks.py, run_eval.py
evals/                  questions.json, results/ (one JSON per run), RESULTS.md
data/sec_filings/       Filings (Markdown + metadata JSON)
```

## Data Source and Credits

- Filings: U.S. Securities and Exchange Commission, [EDGAR](https://www.sec.gov/edgar), downloaded with [edgartools](https://github.com/dgunning/edgartools)
- S&P 500 constituents: [Wikipedia](https://en.wikipedia.org/wiki/List_of_S%26P_500_companies)
