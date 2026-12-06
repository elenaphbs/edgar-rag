# EdgarRAG: Question Answering over SEC 10-K and 10-Q Filings with Passage-Level Citations

**CS 6120 Natural Language Processing, Final Project**

**Author:** Yanyan Wang (@wang.yanya, yanyan3.wang@gmail.com)
**Repository:** https://github.com/elenaphbs/edgar-rag
**Live endpoint:** http://34.178.223.198:8000

---

## 1 Executive Summary and Abstract

Public companies report their business, risks and financial results to the U.S. Securities and Exchange Commission (SEC) in long filings: an annual report (Form 10-K) and quarterly reports (Form 10-Q). A single 10-K in our corpus has up to 1.35 million characters, and the figures an analyst needs sit in large tables. General-purpose chatbots answer questions about these filings from memory, which is out of date and gives no way to check the answer.

EdgarRAG is a retrieval-augmented generation (RAG) system over the latest 10-K and 10-Q of the 30 largest S&P 500 companies: 60 filings, 20.6 MB of text, 17,971 chunks. It is built on the following stack:

- **Search:** Weaviate hybrid search (BGE embeddings plus BM25).
- **Answering:** a tool-calling LLM decides when and how to search the filings.
- **Deployment:** the model runs entirely on our own GPU server, Qwen3-8B served by vLLM on a GCP NVIDIA L4.

Every answer cites the passages it came from. A citation opens the original filing on sec.gov, and the browser scrolls to and highlights the cited passage. Users can therefore check each claim against the source.

We evaluated the system on 28 questions with known answers:

| Model | Accuracy | Average latency |
|---|---|---|
| Claude Sonnet 5.5 (API, reference) | 27/28 | 3.6 s |
| Deployed Qwen3-8B | 22/28 | 5.7 s |

Table: Evaluation results on 28 questions (summary; details in Section 6.2).

The 8B model matches Claude on text, refusal and general questions. It falls behind on reading the right number from large financial tables. All six of its failures are confident wrong numbers, which is why passage-level citations matter.

### 1.1 Heilmeier Catechism

| Question | Answer |
|-----|--------|
| What are you trying to do? | Let anyone ask plain-English questions about public companies' annual and quarterly reports and get short answers they can verify in one click. |
| How is it done today, and what are the limits? | People read 100+ page filings or use general chatbots. Chatbots answer from memory, with stale or invented figures, and give no source to check. |
| What is new in your approach? | Agentic hybrid-search RAG over Item-aware chunks that keep table titles. The LLM is fully self-hosted, and every claim links to the highlighted passage on sec.gov. |
| Who cares? | Investors, students and analysts who need specific facts from filings quickly, and anyone who needs to trust an LLM's number. |
| What difference will it make? | Answers in about 6 s instead of minutes of reading, and wrong answers can be caught by clicking the citation. |
| What are the risks? | The small model misreads table numbers (6 of 28 questions). Mitigations: citations, refusal prompting, and future number verification and XBRL lookup. |
| How much will it cost? | One L4 VM at about $1 per hour while running, with no per-query API cost. Development used the Anthropic API only for the reference baseline. |
| How long will it take? | Built in the final weeks of the semester; scaling to all S&P 500 companies takes hours of embedding on a GPU. |
| What are the midterm and final checks for success? | Working citations for every answer; at least 10k chunks, a local LLM on a public endpoint, at least 75% accuracy on the evaluation set with correct refusals, and answers in under 10 s. |

Table: The Heilmeier Catechism for EdgarRAG.

## 2 Motivation and Impact

### 2.1 The capability and its objective

Questions such as "What was Nvidia's revenue for fiscal 2026?" or "Compare Visa's and Mastercard's net revenue" have exact answers inside the filings. LLMs answering from their parameters invent or misdate such figures [1]. Financial QA benchmarks show the same problem with retrieval: on FinanceBench, GPT-4-Turbo with a shared vector store answered or refused incorrectly on 81% of questions [2].

Errors in this domain are costly: a wrong revenue figure is worse than "not found". Our design goals were therefore:

1. answer only from retrieved filing text;
2. say "not found" when the text is missing;
3. make every claim checkable in one click.

## 3 Background and Related Work

### 3.1 Related work and technologies used

- **Retrieval-augmented generation.** Lewis et al. [1] combine a retriever with a generator so that answers are grounded in an external corpus. We use the "agentic" variant: the LLM calls a search tool, possibly several times, and chooses the query and filters itself, as in ReAct [3] and Toolformer [4]. The model can run one search per company in a comparison, which a fixed retrieve-then-read pipeline cannot do.
- **Hybrid retrieval.** Dense embeddings capture meaning but miss exact terms such as "Item 7", product names and line-item labels. BM25 [5] matches those terms but misses paraphrases. Weaviate's hybrid search fuses both rankings. We use `alpha = 0.5`, which weights the two equally.
- **Embeddings.** BAAI `bge-base-en-v1.5` [6] (110M parameters, 768 dimensions) runs locally. BGE expects an instruction prefix on queries but not on passages, and we follow that.
- **Financial QA over tables.** FinQA [7] and TAT-QA [8] show that numbers in hybrid table-plus-text documents are the hard part. Our error analysis (Section 6) confirms this.
- **Local LLM serving.** Qwen3-8B [9] supports tool calling and a switchable "thinking" mode. vLLM [10] serves it with PagedAttention and an OpenAI-compatible API, so the same client code works with Ollama on a laptop and with vLLM on a GPU server.
- **Passage-level citations.** We use URL Text Fragments [11] (`#:~:text=start,end`). This browser feature, supported in Chrome, Edge, Safari 16.1+ and Firefox 131+, scrolls to and highlights a passage on any web page. It needs no copy of the filing on our side.

### 3.2 Design trade-offs

| Decision | Pros | Cons |
|---|---|---|
| Tool-calling LLM (agentic RAG) instead of fixed retrieve-then-read | The model picks filters (company, 10-K/10-Q), runs one search per company, and skips search for general questions | More LLM calls per question (latency); a small model can choose poor queries |
| 8B local model instead of a frontier API | Meets the "entirely local" requirement, no per-query cost, data stays on our server | Lower accuracy on table numbers (79% vs. 96%) |
| Thinking off | About 4× faster with the same accuracy in our eval | More invented numbers (6 vs. 4 wrong numbers) |
| Hybrid search instead of pure vector search | Exact line-item and Item matches | One more hyperparameter (`alpha`) |
| Citing the live sec.gov page instead of a stored copy | Users verify against the official source | Depends on browser support for text fragments; table cells cannot be highlighted precisely (Section 4.4) |

Table: Design trade-offs.

### 3.3 The data and its origin

- **Source.** SEC EDGAR (https://www.sec.gov/edgar), the public database of all filings by U.S. public companies. The data is public domain. The SEC asks automated clients to identify themselves with a name and email in the User-Agent.
- **Selection.** The 30 largest S&P 500 companies by market capitalization (constituents from Wikipedia [13]). For each company we take the latest 10-K and the latest 10-Q, giving 60 filings.
- **Attributes.** Each filing is stored as Markdown (converted by edgartools from the filing's HTML) plus a metadata JSON with the following fields: ticker, company name, form, period of report, filing date, accession number, GICS sector, and the sec.gov URL.
- **Why it is interesting.**
  - The filings are long and repetitive: forward-looking-statement boilerplate and near-identical risk factors across companies.
  - They mix prose with large numeric tables.
  - The same quantity appears under different names ("net sales", "total revenues", "total net revenue").
  - The same quantity appears for several periods (quarter, nine months, prior year).
  - Answering correctly requires picking the right row, column and period.
- **Structure that helps chunking.** SEC Regulation S-K fixes the section layout:
  - **10-K:** Items 1 to 16, for example Item 1 Business, Item 1A Risk Factors, Item 7 MD&A and Item 8 Financial Statements.
  - **10-Q:** Part I Items 1 to 4 and Part II Items 1 to 6.

  We split each filing by Item and use the standard Item titles, which are more reliable than the headings in the converted Markdown. Tables are explicit in Markdown (`|` rows), so we can keep them whole.
- **How to obtain it.** The repository includes the 60 filings (`data/sec_filings/`). To download them or more:

  ```bash
  export EDGAR_IDENTITY="Your Name you@example.com"  # SEC requires it
  uv run python scripts/download_filings.py --top 30  # included data
  uv run python scripts/download_filings.py --top 0   # all S&P 500
  ```

## 4 Modeling Methodology

### 4.1 System overview

```
                      ┌────────────────────────── GCP VM (g2-standard-8, NVIDIA L4) ───────────────────────────┐
                      │                                                                                       │
 Browser ──HTTP:8000──┼─► FastAPI app (frontend + /api/query)                                                 │
   ▲                  │      │                                                                                │
   │                  │      ├─► RAGSystem ──► LocalAIGenerator ──OpenAI API──► vLLM: Qwen3-8B (bf16, GPU)    │
   │                  │      │                     │  tool calls (≤ 2 rounds)                                 │
   │                  │      │                     ▼                                                          │
   │                  │      │               ToolManager: search_filings, get_filing_outline                  │
   │                  │      │                     │                                                          │
   │                  │      │                     ▼                                                          │
   │                  │      │               VectorStore ──hybrid (BGE vector + BM25)──► Weaviate             │
   │                  │      │                     │                              FilingCatalog (60)          │
   │                  │      │                     │                              FilingContent (17,971)      │
   │                  │      │                     ▼                                                          │
   │                  │      └── answer + sources (label + sec.gov URL#:~:text=start,end)                     │
   └──────────────────┼───────── click a source ──► sec.gov filing, cited passage highlighted                │
                      └───────────────────────────────────────────────────────────────────────────────────────┘

 Offline: EDGAR ──edgartools──► data/sec_filings/*.md + *.json ──DocumentProcessor──► chunks ──BGE──► Weaviate
```

*[For the PDF this will be redrawn as a figure.]*

### 4.2 Ingestion and chunking (`document_processor.py`)

1. **Split by Item.** Item headings are detected with a regular expression (`ITEM 7.`, `Item 1A.`). Lines inside the table of contents and running page headers are skipped, and each Item is labeled with its Regulation S-K title.
2. **Remove noise.** Page numbers (`23.`, `K-12`) and repeated page headers are removed. Prose chunks under 8 words, such as "Not applicable.", are dropped.
3. **Prose chunks.** Paragraphs are packed into chunks of up to 1,500 characters with 200 characters of overlap, so a paragraph is never cut mid-sentence unless it is longer than a chunk.
4. **Table chunks.** Each table is its own chunk, split by rows when it is too long, with the header row repeated. Up to 3 short lines above the table, such as "CONSOLIDATED STATEMENTS OF OPERATIONS" and "(In millions)", are kept with it. Without that title, search could not match a table of bare numbers to a question about revenue. This change moved Micron's income statement from not retrieved to rank 1.
5. **Context prefix.** The text that is embedded and indexed starts with the company, form, period and Item, for example "Apple Inc. 10-K (2026-09-26), Item 8 Financial Statements...". The raw passage is stored separately for display and citation.

### 4.3 Retrieval and answering (`vector_store.py`, `search_tools.py`, `ai_generator.py`)

- **Two Weaviate collections:**
  - `FilingCatalog`: one object per filing, used to resolve company names ("Google" → GOOGL);
  - `FilingContent`: one object per chunk, with filterable ticker and form.
- **The `search_filings(query, company_name?, form_type?)` tool** works in two steps:
  1. It resolves the company, by exact ticker first and then by hybrid search over the catalog.
  2. It runs hybrid search over the content with company and form filters and returns the top 5 passages, each labeled with its source.
- **The `get_filing_outline(company_name?)` tool** lists the filings in the knowledge base or the Items of one filing.
- **The generator runs up to 2 rounds of tool calls**, then makes a final call that tells the model to answer from the results it has, or to say the answer was not found.
- **The system prompt** requires the model to:
  - search before answering any company question;
  - quote numbers exactly with units and period;
  - say "not found" instead of guessing;
  - answer general finance questions without searching.
- **One generator interface, two backends:**
  - `AIGenerator` calls Claude through the Anthropic API;
  - `LocalAIGenerator` calls any OpenAI-compatible server (Ollama or vLLM).

  The choice is one environment variable (`LLM_PROVIDER`). Retrieval, prompts and tools are identical for both, so the evaluation compares only the LLM.
- **Debug log** (`LOG_LEVEL=DEBUG`): every tool call the model makes with its arguments, every search with its filters, `alpha` and the ranked results (score, filing, Item, first 80 characters), and each question with its answer, latency and source count. The evaluation script also saves each question's tool calls. This is how we traced the Nvidia failures to ranking (Section 6.4).

### 4.4 Verifiability: clickable passage citations (`citation.py`)

For every passage the search returns, the system builds a link to the raw filing document on sec.gov with a text fragment:

```
https://www.sec.gov/Archives/edgar/data/320193/.../aapl-20260926.htm
    #:~:text=<first 6 words>,<last 6 words>
```

- **Anchors come from the passage's prose lines.** Markdown syntax is stripped so that the text matches what the browser renders. Lines of at least 6 words are preferred, because a short heading may also appear earlier on the page.
- **We checked every prose chunk.** `scripts/inspect_chunks.py` confirms that the anchors of all 13,555 of 13,555 prose chunks occur in the filing text.
- **Table chunks are anchored on their title lines.** Text fragments cannot match across table cells. If the fragment does not match, the browser still opens the filing at the top.
- **Use the raw document URL.** The SEC's inline-XBRL viewer (`/ix?doc=`) loads the filing in an iframe, where fragments do not work.

The frontend shows the sources under each answer. A source is labeled with company, form, period and Item, for example "Apple Inc. 10-K (2026-09-26), Item 8", and links to that passage.

**Knowing when it is not confident.**

- The prompt and the final-call instruction make "not found in the available filings" the default when the passages do not contain the answer.
- Questions about companies or years outside the knowledge base are declined. In our evaluation, "Netflix revenue" was declined even though company matching returned Coca-Cola.
- *[TODO: confidence badge, if implemented. It would check every number in the answer against the text of the retrieved passages, and show "verified" or list the unverified numbers.]*

### 4.5 Deployment

- **Containers:** `docker-compose.yml` runs Weaviate and the app. `docker-compose.gpu.yml` adds a vLLM container serving `Qwen/Qwen3-8B` in bf16 with tool calling (`hermes` parser), with thinking off. The app waits for vLLM's health check.
- **Server:** a GCP VM (g2-standard-8, one NVIDIA L4 with 24 GB) with a static IP and port 8000 open. No external LLM API is used.
- **Indexing:** the app indexes any new filings in `data/` at startup. Filings already loaded are skipped.
- **Embedding cost:** embedding the corpus on the VM's CPU would take about 5 hours, because the GPU is used by vLLM. The README documents copying a prebuilt Weaviate volume instead.
- *[TODO: automated download inside the Docker startup script, if implemented.]*
- **Replication:** follow [README.md](https://github.com/elenaphbs/edgar-rag#readme), which covers local setup, Docker, Ollama and the GCP/vLLM deployment, plus `pytest` with 178 unit tests.

### 4.6 Hyperparameters

| Hyperparameter | Value | Why this value |
|--------------|----------|------------------------|
| Chunk size (prose) | 1,500 characters | Large enough for a full paragraph together with the figures it discusses. Small enough that prose chunks fit the embedding model's 512-token input (median 251 tokens, 0.1% over 512). Five results are then about 2,000 tokens per search, which keeps the prompt short for an 8B model. The original codebase used 800. |
| Chunk overlap | 200 characters (13%) | A sentence that crosses a chunk boundary appears whole in at least one chunk. |
| Table title lines | up to 3 lines of at most 12 words above a table | Captures a statement title and its units ("(In millions)") without pulling in prose. This is the only value changed because of the evaluation (Section 4.2). |
| Minimum prose chunk | 8 words | Drops fragments such as "Not applicable." |
| Embedding input | 512 tokens | Fixed by BGE; longer text is truncated. |

Table: Chunking and embedding hyperparameters.

| Hyperparameter | Value | Why this value |
|--------------|----------|------------------------|
| Results per search (top-k) | 5 | Tuned (Section 6.4). k = 10 lets Claude answer every question, but the 8B model then stops refusing unanswerable questions. |
| Hybrid weight `alpha` | 0.5 | Tuned (Section 6.4). Equal weight to vector and BM25 scores; 0.75 retrieves better in isolation but makes the deployed model about 2 questions worse. |
| Hybrid fusion | relative score fusion, 100 candidates per leg | Weaviate defaults. Each leg's scores are scaled to 0–1 before weighting, so `alpha` means the same for every query. |
| BM25 `k1`, `b` | 1.2, 0.75 | Weaviate defaults, not tuned. |
| Company matching | best catalog match, no score threshold | An exact ticker match wins. Without a threshold a company outside the corpus (Netflix) maps to the nearest one (Coca-Cola); the model must notice the mismatch (Section 6.3). |

Table: Retrieval hyperparameters. Only top-k and `alpha` were tuned.

| Hyperparameter | Value | Why this value |
|--------------|----------|------------------------|
| Tool-call rounds | 2 | One search per company in a two-company comparison. |
| Conversation history | last 20 exchanges (20 questions + 20 answers) | Long follow-up conversations keep their context. Answers are short, so 20 exchanges add at most a few thousand tokens, well within the 16,384-token context. Only the answer text is kept, not the retrieved passages, so each follow-up searches again. |
| LLM context (vLLM) | 16,384 tokens | Fits two rounds of search results with room to spare on one L4. |
| Thinking mode (Qwen) | off | About 4× faster with the same accuracy (Section 6.2). |
| Sampling (Qwen) | temperature 0.6, top-p 0.95, top-k 20 | Qwen3-8B's own recommended defaults, which vLLM applies; we did not override them. Sampling makes repeated runs differ by about one question (Section 6.5). |
| Sampling (Claude) | API default | Not set; Claude was the reference model, not the deployed one. |
| Max output tokens | 1,500 (Claude), 4,096 (Qwen) | Answers are short; Qwen gets more room in case thinking is turned on. |

Table: Generation hyperparameters.

**Only top-k and `alpha` were tuned against the evaluation (Section 6.4).** The other values were set from the constraints above before the evaluation, and only the table-title rule changed afterwards. Tuning chunk size on a larger evaluation set is future work (Section 7).

**Chunk size is set in characters, but the embedding limit is in tokens.** We counted each chunk with the BGE tokenizer:

| | Median tokens | 95th pct | Max | Over 512 tokens |
|---|---|---|---|---|
| Prose | 251 | 326 | 786 | 19 (0.1%) |
| Tables | 284 | 975 | 1,408 | 1,041 (23.6%) |

Table: Chunk length in BGE tokens.

Tables use more tokens per character than prose, because numbers, `|` separators and `$` signs split into many tokens. The embedding of these 1,041 table chunks covers only their first 512 tokens. BM25 still indexes the full text, which is one reason hybrid search matters for tables. Splitting tables by token count instead of characters would fix this.

## 5 Data and Data Analysis

### 5.1 Data Sources

**Dataset.** The dataset is 60 filings from SEC EDGAR, downloaded with edgartools [12]: the latest 10-K and 10-Q of each of the 30 largest S&P 500 companies by market cap, with constituents from Wikipedia [13]. Periods run from fiscal years ending in late 2025 to quarters ending in November 2026.

#### Corpus size

| | Value |
|---|---|
| Filings | 60 (30 × 10-K, 30 × 10-Q) |
| Text | 20.6 MB of Markdown |
| Filing length (characters) | median 333k, range 91k to 1.35M |
| Chunks | **17,971** (13,555 prose, 4,416 tables) |
| Chunks from 10-Ks / 10-Qs | 12,718 / 5,253 |

Table: Corpus size.

### 5.2 Data Analysis and Exploration

#### Chunks per company

| Statistic | Value |
|---|---|
| Median | 561 |
| Range | 306 (Costco) to 1,122 (JPMorgan) |
| Largest | JPMorgan 1,122 · Palantir 945 · Meta 904 · Merck 836 · Coca-Cola 798 |
| Smallest | Costco 306 · Apple 338 · UnitedHealth 413 · P&G 418 · Home Depot 422 |

Table: Chunks per company.

Banks and companies with long risk-factor sections produce the most chunks. Search returns 5 passages per query, so a question about JPMorgan searches 3.7× as many candidate passages as one about Costco.

#### Where the chunks come from (top Items)

| Form | Item | Chunks |
|---|---|---|
| 10-K | 8 Financial Statements | 3,390 |
| 10-K | 1A Risk Factors | 2,381 |
| 10-Q | Part I, 1 Financial Statements | 1,881 |
| 10-K | 7 MD&A | 1,351 |
| 10-K | 15 Exhibits and Financial Statement Schedules | 1,287 |
| 10-Q | Part II, 1A Risk Factors | 1,277 |
| 10-K | 1 Business | 1,256 |
| 10-Q | Part I, 2 MD&A | 1,085 |

Table: Items with the most chunks.

Financial statements and risk factors make up 50% of all chunks. 1,044 chunks (5.8%) fall before the first Item: the cover page and any text whose Item heading could not be detected.

#### Chunk length (characters)

| | n | 25th pct | Median | 75th pct | 95th pct | Max |
|---|---|---|---|---|---|---|
| Prose | 13,555 | 938 | 1,227 | 1,393 | 1,482 | 4,426 |
| Tables | 4,416 | 435 | 750 | 1,411 | 2,947 | 4,822 |

Table: Chunk length in characters.

Histogram of all chunks:

| Length | 0–250 | 250–500 | 500–750 | 750–1k | 1k–1.25k | 1.25k–1.5k | 1.5k–2k | 2k–3k | 3k–5k |
|---|---|---|---|---|---|---|---|---|---|
| Chunks | 739 | 1,739 | 1,780 | 2,449 | 3,586 | 6,584 | 377 | 585 | 132 |

Table: Histogram of chunk length in characters.

- **Prose chunks** pile up just below the 1,500-character limit, as expected from paragraph packing.
- **Table chunks** are bimodal. Small tables are short, and large financial statements are split by rows but can exceed the limit when a single row-group is long.
- **Outliers above 1,500 characters** are single long paragraphs or wide tables. They are kept whole, but 23.6% of table chunks exceed the embedding model's 512-token input (Section 4.6).

*[For the PDF: histogram figure and chunks-per-company bar chart.]*

#### What the analysis changed

- **Table titles.** Tables are a quarter of the chunks but hold almost every number users ask about. A table of bare numbers ("$ 94,930 | $ 85,777 ...") has little text to match, so we attached the table title and units to each table chunk (Section 4.2).
- **Company filter.** Risk-factor passages are long and similar across companies, so a search without a company filter often returns another company's boilerplate. The tool therefore filters by company whenever the question names one.

## 6 Results and Evaluation

### 6.1 Metrics

- **Accuracy (rule-scored):** a fixed set of 28 questions with known answers taken from the filings, in six categories (table below). A number counts whether it is written in millions ("$478,834 million") or billions ("$478.8 billion"). Every failure was also checked by hand.
- **Failure type:** we split errors into "wrong number given" and "said not found". In finance a confident wrong number is the dangerous error, because it misleads unless checked. "Not found" is safe.
- **Latency:** wall-clock time per question, including all searches and LLM calls. This is the course's "results arrive in reasonable time" requirement.

The six categories:

| Category | # | Example | Correct if |
|------|--|------------|--------|
| numeric | 10 | "What were Apple's total net sales in fiscal 2026?" | the 10-K figure appears |
| quarterly | 5 | "What was Meta's revenue for the three months ended September 30, 2026?" | the 10-Q figure appears |
| comparison | 4 | "Compare Visa's and Mastercard's net revenue in their latest annual reports." | both figures appear |
| text | 4 | "What are Microsoft's business segments?" | all segment names appear |
| unanswerable | 3 | "What were Apple's total net sales in fiscal 2015?" | the answer says it is not available |
| general | 2 | "What is free cash flow?" | key term appears and no search was made |

Table: Evaluation questions by category.

The unanswerable and general categories test the corner cases: refusing when the data is missing, and not searching when it is not needed.

### 6.2 Results

Only the LLM changes; retrieval, prompts and tools are identical.

| Category | Claude Sonnet 5.5 (API) | Qwen3-8B thinking (laptop, 4-bit) | Qwen3-8B no thinking (laptop, 4-bit) | **Qwen3-8B bf16 on L4 (deployed)** |
|---|---|---|---|---|
| numeric | 10/10 | 7/10 | 7/10 | 7/10 |
| quarterly | 5/5 | 4/5 | 5/5 | 5/5 |
| comparison | 3/4 | 1/4 | 1/4 | 2/4 |
| text | 4/4 | 4/4 | 4/4 | 4/4 |
| unanswerable | 3/3 | 3/3 | 2/3 | 2/3 |
| general | 2/2 | 2/2 | 2/2 | 2/2 |
| **Accuracy** | **27/28 (96%)** | 21/28 (75%) | 21/28 (75%) | **22/28 (79%)** |
| **Avg. latency** | 3.6 s | 42.9 s | 10.7 s | **5.7 s** |
| Wrong number / not found | 0 / 1 | 4 / 3 | 6 / 1 | 6 / 0 |

Table: Evaluation results by category. Only the LLM changes.

The laptop runs were on an Apple M3 Pro with 36 GB, using Ollama with the 4-bit Q4_K_M model.

### 6.3 Subjective examples (deployed Qwen3-8B)

**Correct, with verifiable source (4.0 s).**

> **Q:** What were Apple's total net sales in fiscal 2026?
> **A:** Apple's total net sales in fiscal 2026 were $478,834 million.
> **Sources:** Apple Inc. 10-K (2026-09-26), Item 8 · Item 7 (table) · Item 7

Clicking the Item 8 source opens Apple's 10-K on sec.gov with the passage highlighted.

**Correct refusal, out-of-corpus company (4.4 s).**

> **Q:** What was Netflix's revenue in 2025?
> **A:** The provided search results do not contain information about Netflix's revenue in 2025.

Netflix is not in the knowledge base, and company matching returned Coca-Cola's filing. The model noticed the mismatch and declined instead of reporting Coca-Cola's revenue.

**Text question (9.6 s).** Asked for Tesla's reportable segments, the model listed "Automotive" and "Energy Generation and Storage", each with a description drawn from Item 1 of the 10-K.

**General knowledge, no search (2.8 s).** Asked "What is free cash flow?", the model defined it as operating cash flow minus capital expenditures. It did not search and showed no sources, which is the intended behavior.

**Failure: right document, wrong line item (4.7 s).**

> **Q:** How much revenue did Microsoft report for fiscal year 2026?
> **A:** Microsoft reported total revenue of $214.4 billion for fiscal year 2026.

$214.4 billion is Microsoft Cloud revenue. Total revenue is $331,839 million. The cited source is Item 7 of Microsoft's 10-K, so a reader who opens it sees that the figure is labeled "Microsoft Cloud revenue".

**Failure: computed number (11.9 s).** Asked to compare Costco's and Walmart's net sales, the model reported Walmart as $540,700 million, "calculated as" the sum of three segment figures. The true total is $706,413 million. In this run it is the only figure that appears in no filing.

### 6.4 Tuning `alpha` and top-k

Claude's only remaining failures were the two Nvidia questions (Nvidia's revenue, and the Nvidia–AMD comparison), and Qwen also missed Nvidia's revenue. With the debug log (Section 4.3) we found the cause: the income statement that holds the answer ranks 8th to 10th, behind prose paragraphs that repeat "revenue" and "fiscal year", so the top 5 results never contain it. We therefore tuned the two retrieval hyperparameters.

**Step 1: retrieval only.** For the 19 numeric, quarterly and comparison questions (23 company-question pairs), we searched with the question text and checked whether a chunk containing the expected figure reached the top k (`alpha` = 0 is BM25 only, 1 is vector only):

| `alpha` | 0.0 | 0.25 | 0.5 | 0.75 | 1.0 |
|------------------|------|------|------|------|------|
| Answer in top 5 | 12/23 | 13/23 | 13/23 | **16/23** | 15/23 |
| Answer in top 10 | 14/23 | 15/23 | 19/23 | 19/23 | **21/23** |

Table: Retrieval only: is a chunk with the expected figure in the top k?

This favors `alpha` = 0.75 and k = 10.

**Step 2: end to end.** We then ran the full evaluation with both models. Claude is Sonnet 5.5 through the API; Qwen is the deployed Qwen3-8B (bf16) on the L4. Every Qwen configuration was run twice to measure run-to-run variation:

| Configuration | Claude | Qwen run 1 | Qwen run 2 | Qwen refusals |
|--------------------------------|------------|-----------|-----------|-----------|
| `alpha` 0.5, k 5 (**deployed**) | 27/28, 26/28 | 22/28 | 22/28 | 2, 2 |
| `alpha` 0.75, k 5 | 26/28 | 20/28 | 20/28 | 2, 2 |
| `alpha` 1.0, k 5 | 27/28 | 21/28 | 20/28 | 1, 1 |
| `alpha` 0.5, k 10 | **28/28** | 22/28 | 23/28 | **0, 0** |
| `alpha` 0.75, k 10 | **28/28** | 22/28 | 23/28 | **0, 0** |

Table: End-to-end accuracy for each retrieval setting. Refusals: unanswerable questions (of 3) correctly answered with "not found"; one number per run.

**What the end-to-end runs showed:**

- **Retrieval metrics did not transfer to the small model.** At k = 5, `alpha` = 0.5 gave Qwen its best score (22 in both runs), ahead of 1.0 (20.5 on average) and 0.75 (20). `alpha` = 0.75 lost the same three questions each time (Apple, UnitedHealth, Amazon quarterly). Qwen writes keyword queries such as "total net sales fiscal 2026" rather than full questions, and those depend on BM25 matching the statement's line-item label. Claude was unaffected by `alpha`.
- **k = 10 solves the Nvidia question but removes Qwen's refusals.** Claude answered all 28 questions. For Qwen, k = 10 fixed some numeric and quarterly questions but barely changed the total (22.5 on average vs. 22 at k = 5), because in all four k = 10 runs, at either `alpha`, it answered every unanswerable question with an invented figure, for example Apple's fiscal 2026 net sales given as fiscal 2015's. At k = 5 it refused two of the three in most runs. With ten passages in the prompt, the 8B model almost always finds some number that looks plausible.
- **We kept `alpha` = 0.5 and k = 5.** For a financial assistant a wrong number presented as fact is worse than "not found", and k = 10 gave Qwen no real gain in exchange for losing its refusals. A reranker that moves the right statement into the top 5 is the better fix (Section 7).

### 6.5 Analysis and confidence in the results

1. **The 8B model matches Claude on text, refusal and general questions and falls behind on numbers.** The deployed model missed the same three numeric questions in both runs, and all three are retrieval failures rather than reading failures. We reran each search with the query the model sent and found where the correct figure ranks:

| Question | Rank | What the top 5 held instead | Qwen's answer |
|----------------|--------|------------------------------|----------------|
| Microsoft, revenue FY2026 | 7th | MD&A prose, including Microsoft Cloud revenue of $214.4 billion | $214.4 billion (run 1); $198.29 billion (run 2), a figure that appears in no filing |
| Nvidia, revenue FY2026 | 8th | a note: "We recognized revenue of $974 million" (from deferred revenue) | $974 million |
| JPMorgan, total net revenue 2025 | 13th | an international metrics table whose "Total net revenue" row is $24,073 million | $24,073 million |

Table: The deployed model's numeric failures, traced through retrieval.

The question's words sit right next to the wrong number ("revenue", "Total net revenue"), so BM25 ranks these small passages above the consolidated income statement, where the label is one row among dozens. Claude recovers by searching again with other words, or says the figure was not found; the 8B model searches once and answers with the closest match. The query wording matters as well: across the ten numeric questions, the plain query "total revenue" puts the correct table in the top 5 for 9 companies, while "revenue fiscal year", close to what the model writes, does so for only 5, because the year words match MD&A headings such as "Fiscal Year 2026 Compared with Fiscal Year 2025". The remaining numeric errors, in other runs, are reading errors in a retrieved table: the year instead of nine months (Amazon, thinking run) and the wrong fiscal year (AbbVie).

2. **The deployed model's errors are checkable.** Five of its 6 wrong numbers are real figures from the company's filings attached to the wrong question, so the cited passage exposes them. This is the main argument for passage-level citations over a bare answer. Invented figures are rarer but do occur: Walmart's computed total in the first run and Microsoft's $198.29 billion in the second.
3. **Full precision (bf16 on L4) did not change the error pattern** compared with the 4-bit laptop model, but it made answers about 2× faster (5.7 s vs. 10.7 s).
4. **Thinking mode cut invented numbers (6 → 4) but not overall accuracy, at about 4× the latency.** We deploy with thinking off for responsiveness.
5. **Two of Claude's three failures in the first baseline (25/28) were system bugs, not model errors:**
   - a crash when the model returned only a thinking block after the last search round;
   - table titles split from their tables.

   Fixing both raised Claude to 27/28 and helped every model.

**How much confidence these results deserve:**

- The scorer marks a refusal by phrases such as "not found" or "not mentioned". We found correct refusals worded in ways it missed, added those phrases, and rescored every run with the same list; the numbers in this report are after rescoring.
- With 28 questions, a difference of one question is within run-to-run variation: repeated runs of the same configuration differed by at most one question (Claude 27 vs. 26; every Qwen pair in Section 6.4). Qwen samples at temperature 0.6. The `alpha` comparison in Section 6.4 rests on differences of 1 to 2 questions that repeated in both runs, so it is suggestive rather than conclusive. The loss of refusals at k = 10 is the clearest effect: 0 of 12 unanswerable questions refused across the four k = 10 runs, against 10 of 18 across the six k = 5 runs.
- The gap between Claude (96%) and Qwen (75–79%) is larger than that.
- The category-level pattern is consistent across all three Qwen configurations: perfect on text and general questions, weaker on numbers.
- Rule-based scoring can mark an unexpectedly worded correct answer wrong. We reviewed every failure by hand.

## 7 Conclusions and Future Work

**What we learned.**

- **Retrieval engineering mattered as much as the model.** Keeping a table's title with the table and filtering by company fixed failures that no prompt change could.
- **A small local model is good enough for prose questions and refusals.** It is not yet reliable at extracting exact numbers from large financial tables.
- **Its errors are usually "right document, wrong cell".** That makes verifiability, a one-click link to the highlighted source passage, the most useful safety feature for a domain where wrong numbers are costly.

**Applications.** The same design applies to any long, regulated, structured document set where answers must be checkable: earnings call transcripts, 8-K current reports, credit agreements, clinical trial protocols, and internal policy manuals.

**Future work.**

1. **Number verification.** Check each number in the answer against the retrieved passages and flag the unsupported ones; this would have caught Walmart's computed total. More broadly, use attribution and NLI-based checks [14].
2. **Structured financial data.** The SEC publishes XBRL company facts (`/api/xbrl/companyfacts`), which tag every reported figure with its concept and period, for example `Revenues` for FY2026. A tool that queries those facts would answer "total revenue" exactly, leaving RAG for explanations [7, 8]. It targets the deployed model's numeric failures directly: all three are ranking failures in which the income statement never reaches the model (Section 6.5).
3. **Retrieval.** Tune chunk size, and re-tune top-k and `alpha`, on a larger evaluation set, and split table chunks by token count so that none exceeds the embedding limit (Section 4.6). Add a cross-encoder reranker: Nvidia's income statement ranks 8th to 10th behind prose that mentions "fiscal 2026 revenue", and returning 10 results instead costs the 8B model its refusals (Section 6.4). Also handle companies outside the corpus: "Boeing" resolves to GE Aerospace and the 8B model then reports GE's revenue as Boeing's. A score threshold does not fix this, because "Facebook" → Meta is further away (cosine distance 0.50) than "Boeing" → GE (0.39); company aliases in the catalog, plus telling the model which company a name was matched to, are more promising.
4. **Scale.** The pipeline already downloads all S&P 500 companies (`--top 0`, about 1,000 filings and an estimated 300k chunks). Embedding on a GPU instead of the VM's CPU and adding Weaviate shards are the main steps. History (multiple years per company) would enable trend questions.
5. **Larger or fine-tuned local model.** Qwen3-32B in 4-bit (about 18 GB of weights) fits on one L4 with a short context, or on an A100. Alternatively, fine-tune the 8B model on FinQA/TAT-QA-style table questions.
6. **Larger evaluation.** Use more questions with repeated runs and confidence intervals, an LLM-judge for free-text answers, and benchmarks such as FinanceBench [2].

## Contributions

Yanyan Wang is the only team member and did all of the work: the data pipeline and chunking, retrieval and Weaviate, LLM integration and the GCP deployment, the evaluation, the frontend, the report and the slides.

## References


[1] P. Lewis et al. "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks." NeurIPS 2020.

[2] P. Islam et al. "FinanceBench: A New Benchmark for Financial Question Answering." arXiv:2311.11944, 2023.

[3] S. Yao et al. "ReAct: Synergizing Reasoning and Acting in Language Models." ICLR 2023.

[4] T. Schick et al. "Toolformer: Language Models Can Teach Themselves to Use Tools." NeurIPS 2023.

[5] S. Robertson and H. Zaragoza. "The Probabilistic Relevance Framework: BM25 and Beyond." Foundations and Trends in IR, 2009.

[6] S. Xiao et al. "C-Pack: Packaged Resources To Advance General Chinese Embedding" (BGE). arXiv:2309.07597, 2023.

[7] Z. Chen et al. "FinQA: A Dataset of Numerical Reasoning over Financial Data." EMNLP 2021.

[8] F. Zhu et al. "TAT-QA: A Question Answering Benchmark on a Hybrid of Tabular and Textual Content in Finance." ACL 2021.

[9] Qwen Team. "Qwen3 Technical Report." arXiv:2505.09388, 2025.

[10] W. Kwon et al. "Efficient Memory Management for Large Language Model Serving with PagedAttention." SOSP 2023.

[11] WICG. "URL Fragment Text Directives." <https://wicg.github.io/scroll-to-text-fragment/>

[12] D. Gunning. edgartools. <https://github.com/dgunning/edgartools>

[13] Wikipedia. "List of S&P 500 companies." <https://en.wikipedia.org/wiki/List_of_S%26P_500_companies>

[14] T. Gao et al. "Enabling Large Language Models to Generate Text with Citations" (ALCE). EMNLP 2023.
