"""
Minimal evaluation: run the questions in evals/questions.json through the RAG
system with the configured LLM, check each answer, and print accuracy and
latency per category. Run it once per model, then compare the saved results.

Usage (from the repo root, Weaviate running):
    uv run python scripts/run_eval.py                       # run all questions
    uv run python scripts/run_eval.py --questions evals/test_questions.json   # held-out test set
    uv run python scripts/run_eval.py --ids num-01,cmp-02   # run a few
    uv run python scripts/run_eval.py --compare evals/results/a.json evals/results/b.json
    uv run python scripts/run_eval.py --rescore evals/results/*.json   # after changing the scoring rules
"""

import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(ROOT, "backend"))

REFUSAL_PHRASES = ["not found", "not available", "no information", "does not contain",
                   "do not contain", "doesn't contain", "not included", "not in the",
                   "unable to find", "couldn't find", "could not find", "not have",
                   "don't give", "do not give", "doesn't give", "does not give",
                   "don't report", "do not report", "doesn't report", "does not report",
                   "don't include", "do not include", "doesn't include", "does not include",
                   "not provided", "aren't in", "isn't in", "weren't in", "wasn't in",
                   "not mentioned", "not explicitly mentioned", "cannot be determined", "did not find", "not explicitly stated", "not stated",
                   "don't say", "do not say", "doesn't say", "does not say",
                   "do not provide", "does not provide", "doesn't provide", "outside the scope", "not a topic covered"]


def fact_present(fact: str, answer: str) -> bool:
    """Numbers like '478,834' (in millions) also match '478834', '$478.8 billion' or '$478.83 billion'"""
    if re.fullmatch(r"[\d,]+", fact):
        digits = fact.replace(",", "")
        plain = answer.replace(",", "")
        billions = [f"{int(digits) / 1000:.1f}", f"{int(digits) / 1000:.2f}"]
        return digits in plain or any(b in plain for b in billions)
    return fact.lower() in answer.lower()


def is_correct(q: dict, answer: str, sources: list) -> bool:
    if q["category"] == "unanswerable":
        return any(p in answer.lower() for p in REFUSAL_PHRASES)
    # an answer must cite the filings it came from, so that it can be checked
    return bool(sources) and all(fact_present(f, answer) for f in q["key_facts"])


DEV_QUESTIONS = os.path.join(ROOT, "evals", "questions.json")


def load_questions(path: str = DEV_QUESTIONS, ids: str = None) -> list:
    """Questions from a JSON file (default: the development set), optionally only the given ids"""
    with open(path) as f:
        questions = json.load(f)
    if ids:
        questions = [q for q in questions if q["id"] in ids.split(",")]
    return questions


def run(args):
    from config import config, setup_logging
    from rag_system import RAGSystem

    setup_logging(config.LOG_LEVEL)  # LOG_LEVEL=DEBUG prints every tool call and ranked result

    questions = load_questions(args.questions, args.ids)

    rag = RAGSystem(config)
    records = []
    for q in questions:
        start = time.time()
        try:
            answer, sources, _ = rag.query(q["question"])
            error = None
        except Exception as e:
            answer, sources, error = "", [], repr(e)
        record = {**q, "answer": answer, "sources": sources, "error": error,
                  "tool_calls": list(rag.tool_manager.last_tool_calls),
                  "evidence": rag.last_evidence,
                  "latency_s": round(time.time() - start, 2),
                  "correct": error is None and is_correct(q, answer, sources)}
        records.append(record)
        print(f"{q['id']:<8} {'OK ' if record['correct'] else 'BAD'} {record['latency_s']:>6}s  {error or ''}")

    model = config.llm_model_name
    if args.retrieval_tag:
        model += f" alpha={config.HYBRID_ALPHA} k={config.MAX_RESULTS}"
        model += f" rerank={config.RERANK_CANDIDATES}" if config.RERANK_MODEL else " rerank=off"
    if rag.metric_tool:
        model += " xbrl"  # the get_financial_metric tool was available
    if config.VERIFY_ANSWERS:
        model += " evidence"  # passages were checked before the answer was written
    question_set = os.path.splitext(os.path.basename(args.questions))[0]
    if os.path.abspath(args.questions) != DEV_QUESTIONS:
        model += f" {question_set}"  # e.g. "... evidence test_questions" for the held-out test set
    file_stem = re.sub(r"[^\w.-]+", "-", model).strip("-")
    os.makedirs(os.path.join(ROOT, "evals", "results"), exist_ok=True)
    path = os.path.join(ROOT, "evals", "results", f"{file_stem}_{datetime.now():%Y%m%d-%H%M%S}.json")
    json.dump({"model": model, "records": records}, open(path, "w"), indent=2)
    print(f"\nSaved {path}\n")
    print(table([{"model": model, "records": records}]))


def summarize(records: list) -> dict:
    groups = defaultdict(list)
    for r in records:
        groups[r["category"]].append(r)
        groups["overall"].append(r)
    return {cat: (sum(r["correct"] for r in rs), len(rs),
                  sum(r["latency_s"] for r in rs) / len(rs)) for cat, rs in groups.items()}


def table(results: list) -> str:
    """Markdown table: rows = categories, columns = accuracy / avg latency per model"""
    summaries = [summarize(r["records"]) for r in results]
    cats = list(summaries[0])
    cats.append(cats.pop(cats.index("overall")))
    header = "| Category | " + " | ".join(f"{r['model']} accuracy | {r['model']} avg latency" for r in results) + " |"
    lines = [header, "|" + "---|" * (1 + 2 * len(results))]
    for cat in cats:
        cells = []
        for s in summaries:
            ok, n, latency = s.get(cat, (0, 0, 0))
            cells.append(f"{ok}/{n} ({100 * ok / n:.0f}%) | {latency:.1f}s" if n else "- | -")
        lines.append(f"| {cat} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def rescore(paths: list):
    """Re-apply is_correct to saved results (after a scoring fix); rewrites 'correct' in place"""
    for path in paths:
        with open(path) as f:
            result = json.load(f)
        changed = []
        for r in result["records"]:
            correct = r["error"] is None and is_correct(r, r["answer"], r["sources"])
            if correct != r["correct"]:
                changed.append(f"{r['id']} {'BAD->OK' if correct else 'OK->BAD'}")
                r["correct"] = correct
        if changed:  # rewrite only when a score changed, so unchanged files keep their exact bytes
            with open(path, "w") as f:
                json.dump(result, f, indent=2)
        total = sum(r["correct"] for r in result["records"])
        print(f"{os.path.basename(path)}: {total}/{len(result['records'])}  {', '.join(changed) or 'unchanged'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ids", help="comma-separated question ids")
    parser.add_argument("--questions", default=DEV_QUESTIONS,
                        help="question file (default: evals/questions.json, the development set)")
    parser.add_argument("--compare", nargs="+", help="results files to compare")
    parser.add_argument("--rescore", nargs="+", help="results files to re-score in place with the current rules")
    parser.add_argument("--retrieval-tag", action="store_true",
                        help="add HYBRID_ALPHA, MAX_RESULTS and reranking to the model name, for retrieval sweeps")
    args = parser.parse_args()
    if args.rescore:
        rescore(args.rescore)
    elif args.compare:
        print(table([json.load(open(p)) for p in args.compare]))
    else:
        run(args)
