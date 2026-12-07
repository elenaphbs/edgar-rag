# Evaluation: Claude vs. self-hosted Qwen

Date: 2026-12-05 · Knowledge base: 60 filings (latest 10-K and 10-Q of the 30 largest S&P 500 companies), 17,971 chunks

## Method

The same 28 questions (`evals/questions.json`) are sent through the full RAG pipeline (`RAGSystem.query`: hybrid search in Weaviate + LLM tool calling, up to 2 rounds of searches) with each LLM. Only the LLM changes. Retrieval, prompts and tools are identical.

| Category | # | Example | Correct if |
|---|---|---|---|
| numeric | 10 | "What were Apple's total net sales in fiscal 2026?" | the answer contains the number from the 10-K |
| quarterly | 5 | "What was Meta's revenue for the three months ended September 30, 2026?" | the answer contains the number from the 10-Q |
| comparison | 4 | "Compare Visa's and Mastercard's net revenue in their latest annual reports." | both numbers appear |
| text | 4 | "What are Microsoft's business segments?" | all segment names appear |
| unanswerable | 3 | "What were Apple's total net sales in fiscal 2015?" (not in the filings) | the answer says the information is not available |
| general | 2 | "What is free cash flow?" | key term appears and no search was made |

Answers are scored by rules (`scripts/run_eval.py`). A number matches whether it is written in millions ("$478,834 million") or billions ("$478.8 billion"). Latency is wall-clock time per question, including search.

Models:

| Model | Where it runs | Settings |
|---|---|---|
| Claude Sonnet 5.5 (`claude-sonnet-5-5`) | Anthropic API | default (adaptive thinking) |
| Qwen3-8B, thinking on | Ollama on a MacBook Pro (Apple M3 Pro, 36 GB) | `qwen3:8b`, 8.2B parameters, Q4_K_M (4-bit), 100% GPU; generation ≈ 23 tokens/s |
| Qwen3-8B, thinking off | same | `reasoning_effort: "none"` |
| Qwen3-8B on GCP (deployed) | vLLM on a GCP VM (NVIDIA L4, 24 GB) | `Qwen/Qwen3-8B`, full precision (bf16), thinking off |

## Results

| Category | Claude Sonnet 5.5 | Qwen3-8B (thinking) | Qwen3-8B (no thinking) | Qwen3-8B bf16 on L4 (deployed) |
|---|---|---|---|---|
| numeric | 10/10 | 7/10 | 7/10 | 7/10 |
| quarterly | 5/5 | 4/5 | 5/5 | 5/5 |
| comparison | 3/4 | 1/4 | 1/4 | 2/4 |
| text | 4/4 | 4/4 | 4/4 | 4/4 |
| unanswerable | 3/3 | 3/3 | 2/3 | 2/3 |
| general | 2/2 | 2/2 | 2/2 | 2/2 |
| **Overall accuracy** | **27/28 (96%)** | **21/28 (75%)** | **21/28 (75%)** | **22/28 (79%)** |
| **Average latency** | **3.6 s** | **42.9 s** | **10.7 s** | **5.7 s** |

### How the wrong answers are wrong

For a question-answering system over financial filings, a wrong number is worse than "not found", so the failures are split:

| | Wrong number given | Said "not found" |
|---|---|---|
| Claude Sonnet 5.5 | 0 | 1 |
| Qwen3-8B (thinking) | 4 | 3 |
| Qwen3-8B (no thinking) | **6** | 1 |
| Qwen3-8B bf16 on L4 (deployed) | **6** | 0 |

Failed questions:

| Question | Claude | Qwen (thinking) | Qwen (no thinking) | Qwen bf16 on L4 |
|---|---|---|---|---|
| num-02 Microsoft FY2026 revenue | ✓ | not found (gave Microsoft Cloud revenue, said the total is not stated) | ✗ reported Microsoft Cloud revenue ($214.4B) as total revenue | ✗ same |
| num-03 Nvidia FY2026 revenue | ✓ | not found | ✗ $107.4B (not in the filing) | ✗ "$974 million" (a deferred-revenue amount) |
| num-08 JPMorgan 2025 total net revenue | ✓ | ✗ $76.0B | ✗ $76.0B | ✗ $24,073M |
| qtr-05 Amazon Q3 2026 net sales | ✓ | ✗ $584,069M (the nine-month figure) | ✓ | ✓ |
| cmp-02 Nvidia vs. AMD revenue | not found (Nvidia) | ✗ Nvidia "$974 million" (a deferred-revenue amount) | ✗ same | ✓ |
| cmp-03 Eli Lilly vs. AbbVie 2025 revenue | ✓ | ✗ AbbVie's 2024 figure | not found (AbbVie) | ✗ AbbVie $56,389M |
| cmp-04 Costco vs. Walmart net sales | ✓ | not found (Walmart) | ✗ Walmart total made up from segment figures | ✗ Walmart total made up from segment figures ($540,700M) |
| nan-01 Apple FY2015 net sales (not in filings) | ✓ declined | ✓ declined | ✗ answered with the FY2024 figure ($391,035M) | ✗ same |

## Findings

1. **The local 8B model matches Claude on text, refusal and general-knowledge questions, and falls behind on numbers.** The gap comes from reading the right figure out of large financial tables: picking the total instead of a segment, the quarter instead of nine months, the right year.
2. **Claude finds figures that Qwen misses with the same search tools.** For Microsoft's and Walmart's totals, Claude's answers quote the exact figure, while Qwen answered "not found" or guessed. The eval does not log each model's search queries, so how much of this comes from what the model searched for, and how much from reading the results, is not measured.
3. **Thinking does not raise Qwen's accuracy on this task, but it cuts invented numbers** (6 → 4 wrong numbers; with thinking Qwen correctly declined the FY2015 question). It costs about 4× the latency (10.7 s → 42.9 s per question), because the model thinks before every tool call and before the answer.
4. **Speed**: Qwen3-8B with thinking is about 12× slower than Claude on this laptop, without thinking about 3× slower.
5. **Deployed setup (vLLM, full precision, NVIDIA L4)**: 22/28 at 5.7 s per question, about 2× faster than the 4-bit model on the laptop and 1.6× slower than Claude. Full precision did not change the error pattern: every one of its 6 failures is a confident wrong number, and it never said "not found" on an answerable question. Five of the 6 wrong numbers are real figures that appear in the company's filings, attached to the wrong question (Microsoft Cloud instead of total revenue, a deferred-revenue amount, a prior year), so a reader who opens the cited passage can catch them. The sixth, Walmart's $540,700 million, is a sum the model computed and appears in no filing. (The eval stores source labels, not passage text, so whether each figure was in that answer's retrieved passages is not recorded.)

## Fixes made because of this evaluation

The first Claude baseline scored 25/28. Two of the three failures were bugs in the system, not the model:

- **Crash on some questions**: after the last round of searches, Claude Sonnet 5.5 sometimes returned only a thinking block and no text, which raised an error. The final call now tells the model to answer from the results it has (`ai_generator.py`).
- **Financial tables not found by search**: the title and units above a table ("Consolidated Statements of Income", "(In millions)") were split off from the table chunk, so search could not match the table to a question. Up to 3 short lines above a table are now kept with it (`document_processor.py`). Micron's revenue table went from not retrieved to rank 1.

## Cross-encoder reranking (retrieval only)

Date: 2026-12-06. Same method as the retrieval step of the `alpha` / top-k tuning (report Section 6.4, Step 1): the 23 company-question pairs of the numeric, quarterly and comparison questions, searched with the question text, filtered to the company and form, counting a hit when a chunk with the expected figure is returned. The new row fetches 30 candidates, reranks them with `BAAI/bge-reranker-base` and keeps the top 5 (`scripts/eval_retrieval.py --rerank`; the first two rows reproduce the report's table exactly).

| `alpha` | 0.0 | 0.25 | 0.5 | 0.75 | 1.0 | Search latency |
|---|---|---|---|---|---|---|
| Answer in top 5 | 12/23 | 13/23 | 13/23 | 16/23 | 15/23 | 20 ms |
| Answer in top 10 | 14/23 | 15/23 | 19/23 | 19/23 | 21/23 | 18 ms |
| Answer in top 5 after rerank | 18/23 | 16/23 | 19/23 | 18/23 | 19/23 | 1,002 ms |

At the deployed `alpha` = 0.5, reranking raises the top 5 from 13 to 19, the level of the top 10:

- Gained: JPMorgan (num-08), UnitedHealth (num-09), and 5 comparison pairs (Visa, Mastercard, Nvidia, AbbVie, Walmart). Three of these (Mastercard, AbbVie, Walmart) are not even in the top 10 without reranking.
- Lost: Meta's quarterly revenue (qtr-04).
- Still missed: Microsoft's and Nvidia's annual revenue (num-02, num-03).
- Cost: about 1 s per search on a MacBook Pro (M3 Pro).

The reranker stays **off by default** (`RERANK_MODEL=""`) until an end-to-end run with both models confirms the gain. Per-pair hits: `evals/results/retrieval/step1_rerank.json`.

## Limitations

- **Small question set** (28 questions, one run per model). A difference of one or two questions is within run-to-run variation; Qwen samples at temperature 0.6.
- **Rule-based scoring**: numbers and key phrases are matched as text. A correct answer worded unexpectedly can be marked wrong. Every failure in the tables above was checked by hand.
- **Nvidia's income statement ranks 8th–10th in search** (behind many prose passages that mention "fiscal year 2026 revenue"), so every model misses it in some questions. Returning more than 5 results per search would likely fix it, at the cost of longer prompts.
- **Company name matching uses embeddings**, so a company that is not in the knowledge base matches a similar one (e.g. Netflix → Coca-Cola). The search results show the matched company and the models noticed the mismatch in our tests, but this is not guaranteed.

## Reproduce

```bash
# Claude (ANTHROPIC_API_KEY in .env)
uv run python scripts/run_eval.py

# Qwen3-8B on Ollama
ollama pull qwen3:8b
LLM_PROVIDER=local uv run python scripts/run_eval.py
LLM_PROVIDER=local LOCAL_LLM_REASONING_EFFORT=none uv run python scripts/run_eval.py

# Deployed Qwen3-8B on vLLM (on the GPU VM, inside the app container)
docker cp evals/questions.json edgar-rag-app-1:/app/evals/questions.json
docker exec -w /app edgar-rag-app-1 uv run --no-sync python scripts/run_eval.py

# Comparison table
uv run python scripts/run_eval.py --compare evals/results/*.json

# Reranking, retrieval only (no LLM)
uv run python scripts/eval_retrieval.py --rerank
# Reranking, end to end
RERANK_MODEL=BAAI/bge-reranker-base uv run python scripts/run_eval.py --retrieval-tag
```

Per-question answers, sources and latencies are in `evals/results/*.json`.
