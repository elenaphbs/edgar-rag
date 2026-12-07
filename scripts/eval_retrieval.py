"""
Retrieval-only evaluation (no LLM), as in report Section 6.4, Step 1.

For the numeric, quarterly and comparison questions in evals/questions.json
(23 company-question pairs: a comparison counts once per company), search with
the question text, filtered to the company and form (10-Q for the quarterly
questions, 10-K otherwise), and check whether a chunk containing the expected
figure reaches the top k, for each hybrid `alpha`. This reproduces the report's
Step 1 table exactly. Optionally adds a row for the
cross-encoder reranker: fetch RERANK_CANDIDATES chunks, rerank, keep the top 5.

Usage (from the repo root, Weaviate running):
    uv run python scripts/eval_retrieval.py                      # top 5 / top 10 per alpha
    uv run python scripts/eval_retrieval.py --rerank             # plus top 5 after rerank
"""

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(ROOT, "backend"))
sys.path.append(os.path.join(ROOT, "scripts"))

from run_eval import fact_present  # noqa: E402

ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]
CATEGORIES = {"numeric", "quarterly", "comparison"}

# Ticker of each question's company, in the order of its key_facts
TICKERS = {
    "num-01": ["AAPL"], "num-02": ["MSFT"], "num-03": ["NVDA"], "num-04": ["GOOGL"],
    "num-05": ["META"], "num-06": ["TSLA"], "num-07": ["LLY"], "num-08": ["JPM"],
    "num-09": ["UNH"], "num-10": ["MU"],
    "qtr-01": ["AAPL"], "qtr-02": ["MSFT"], "qtr-03": ["NVDA"], "qtr-04": ["META"],
    "qtr-05": ["AMZN"],
    "cmp-01": ["V", "MA"], "cmp-02": ["NVDA", "AMD"], "cmp-03": ["LLY", "ABBV"],
    "cmp-04": ["COST", "WMT"],
}


def load_pairs():
    """(question id, question text, ticker, expected figure) for each company-question pair"""
    with open(os.path.join(ROOT, "evals", "questions.json")) as f:
        questions = json.load(f)
    pairs = []
    for q in questions:
        if q["category"] in CATEGORIES:
            for ticker, fact in zip(TICKERS[q["id"]], q["key_facts"]):
                pairs.append((q["id"], q["question"], ticker, fact))
    return pairs


def hits(store, pairs, k):
    """Pairs whose expected figure is in the top k, and the mean search latency"""
    found, latencies = [], []
    for qid, question, ticker, fact in pairs:
        form = "10-Q" if qid.startswith("qtr") else "10-K"
        start = time.time()
        results = store.search(question, company_name=ticker, form_type=form, limit=k)
        latencies.append(time.time() - start)
        if any(fact_present(fact, text) for text in results.documents):
            found.append(f"{qid}/{ticker}")
    return found, sum(latencies) / len(latencies)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rerank", action="store_true", help="add a row: top 5 after cross-encoder reranking")
    args = parser.parse_args()

    from config import config
    from vector_store import VectorStore

    rerank_model = config.RERANK_MODEL or "BAAI/bge-reranker-base"
    store = VectorStore(
        config.WEAVIATE_HOST, config.WEAVIATE_PORT, config.WEAVIATE_GRPC_PORT,
        config.EMBEDDING_MODEL, config.MAX_RESULTS, config.HYBRID_ALPHA,
        config.EMBEDDING_QUERY_PREFIX,
        rerank_model=rerank_model if args.rerank else None,
        rerank_candidates=config.RERANK_CANDIDATES,
    )
    reranker = store.reranker
    pairs = load_pairs()

    rows = {"Answer in top 5": {}, "Answer in top 10": {}}
    if args.rerank:
        rows[f"Answer in top 5 after rerank ({config.RERANK_CANDIDATES} candidates)"] = {}
    latency = {name: [] for name in rows}
    try:
        for alpha in ALPHAS:
            store.alpha = alpha
            store.reranker = None
            for name, k in (("Answer in top 5", 5), ("Answer in top 10", 10)):
                rows[name][alpha], lat = hits(store, pairs, k)
                latency[name].append(lat)
            if args.rerank:
                store.reranker = reranker
                name = list(rows)[2]
                rows[name][alpha], lat = hits(store, pairs, 5)
                latency[name].append(lat)
    finally:
        store.close()

    print(f"\n{len(pairs)} company-question pairs, query = question text, company + form filter\n")
    print("| `alpha` | " + " | ".join(str(a) for a in ALPHAS) + " | search latency |")
    print("|---|" + "---|" * (len(ALPHAS) + 1))
    for name, by_alpha in rows.items():
        cells = [f"{len(by_alpha[a])}/{len(pairs)}" for a in ALPHAS]
        mean_ms = 1000 * sum(latency[name]) / len(latency[name])
        print(f"| {name} | " + " | ".join(cells) + f" | {mean_ms:.0f} ms |")

    out_dir = os.path.join(ROOT, "evals", "results", "retrieval")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "step1_rerank.json" if args.rerank else "step1.json")
    with open(path, "w") as f:
        json.dump({"pairs": len(pairs), "rerank_model": rerank_model if args.rerank else None,
                   "rerank_candidates": config.RERANK_CANDIDATES,
                   "rows": {name: {str(a): found for a, found in by_alpha.items()}
                            for name, by_alpha in rows.items()}}, f, indent=2)
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
