"""Run the held-out evaluation and write results/metrics.json.

Usage:
    python -m rag_eval_lab.evaluate
    python -m rag_eval_lab.evaluate --show-misses

The evaluation set is held out in the sense that matters for
retrieval: questions and gold labels were written against the corpus
documents, not tuned against either retriever's output. Numbers
reported here are whatever the code produces — if the baseline wins
on some metric, the table says so.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .chunking import chunk_corpus
from .corpus import PROJECT_ROOT, load_documents, load_eval_questions
from .metrics import recall_at_k, reciprocal_rank, summarize_latencies
from .retrievers import LsaRetriever, TfidfRetriever, _BaseRetriever

RESULTS_PATH = PROJECT_ROOT / "results" / "metrics.json"
RECALL_KS = (1, 3, 5)


def evaluate_retriever(
    retriever: _BaseRetriever,
    questions,
    show_misses: bool = False,
) -> dict:
    """Score one fitted retriever over the held-out questions."""
    # One throwaway query so first-call overhead (lazy imports, BLAS
    # warm-up) does not land in the first question's latency.
    retriever.search("warm up query", top_k_docs=1)

    recalls: dict[int, list[float]] = {k: [] for k in RECALL_KS}
    reciprocal_ranks: list[float] = []
    latencies: list[float] = []
    misses: list[dict] = []

    for question in questions:
        # Time each query over repeated runs and keep the median, so a
        # single scheduling hiccup does not become the reported number.
        outcome = None
        timings: list[float] = []
        for _ in range(5):
            outcome = retriever.search(question.question, top_k_docs=10)
            timings.append(outcome.latency_ms)
        median_latency = float(np.median(timings))
        ranked_ids = [r.doc_id for r in outcome.results]
        for k in RECALL_KS:
            recalls[k].append(recall_at_k(ranked_ids, question.gold_doc_ids, k))
        rr = reciprocal_rank(ranked_ids, question.gold_doc_ids)
        reciprocal_ranks.append(rr)
        latencies.append(median_latency)
        if rr == 0.0 or ranked_ids[0] not in question.gold_doc_ids:
            misses.append(
                {
                    "question_id": question.question_id,
                    "question": question.question,
                    "gold_doc_ids": list(question.gold_doc_ids),
                    "top_3": ranked_ids[:3],
                }
            )

    summary = {
        f"recall_at_{k}": round(float(sum(v) / len(v)), 4)
        for k, v in recalls.items()
    }
    summary["mrr"] = round(float(sum(reciprocal_ranks) / len(reciprocal_ranks)), 4)
    summary.update(
        {k: round(v, 3) for k, v in summarize_latencies(latencies).items()}
    )
    if show_misses:
        summary["misses"] = misses
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--show-misses",
        action="store_true",
        help="include per-question misses (gold doc not ranked first) in the output",
    )
    parser.add_argument(
        "--max-sentences",
        type=int,
        default=3,
        help="sentences per chunk (default: 3)",
    )
    parser.add_argument(
        "--overlap-sentences",
        type=int,
        default=1,
        help="sentences of overlap between chunks (default: 1)",
    )
    args = parser.parse_args()

    documents = load_documents()
    questions = load_eval_questions(
        valid_doc_ids={d.doc_id for d in documents}
    )
    chunks = chunk_corpus(
        documents,
        max_sentences=args.max_sentences,
        overlap_sentences=args.overlap_sentences,
    )

    retrievers = [
        TfidfRetriever(chunks).fit(),
        LsaRetriever(chunks, n_components=32).fit(),
    ]

    results: dict = {
        "corpus": {
            "documents": len(documents),
            "chunks": len(chunks),
            "chunking": {
                "max_sentences": args.max_sentences,
                "overlap_sentences": args.overlap_sentences,
            },
        },
        "eval_set": {"questions": len(questions)},
        "retrievers": {},
    }
    for retriever in retrievers:
        results["retrievers"][retriever.name] = evaluate_retriever(
            retriever, questions, show_misses=args.show_misses
        )

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    print(
        f"Corpus: {len(documents)} documents -> {len(chunks)} chunks | "
        f"Eval: {len(questions)} held-out questions\n"
    )
    header = f"{'retriever':<12} {'R@1':>6} {'R@3':>6} {'R@5':>6} {'MRR':>6} {'mean ms':>9} {'p95 ms':>9}"
    print(header)
    print("-" * len(header))
    for name, scores in results["retrievers"].items():
        print(
            f"{name:<12} {scores['recall_at_1']:>6.3f} {scores['recall_at_3']:>6.3f} "
            f"{scores['recall_at_5']:>6.3f} {scores['mrr']:>6.3f} "
            f"{scores['mean_latency_ms']:>9.3f} {scores['p95_latency_ms']:>9.3f}"
        )
    print(f"\nWrote {RESULTS_PATH}")


if __name__ == "__main__":
    main()
