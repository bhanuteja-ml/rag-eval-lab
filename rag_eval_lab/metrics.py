"""Retrieval metrics: Recall@k, MRR, and latency percentiles.

Gold labels are document ids, so metrics are computed over the
document ranking (chunks already aggregated to documents by the
retrievers). Recall@k answers "did the right document make the
shortlist the generator will see?" — in a RAG system, a document
that is not retrieved cannot be cited, so recall at small k is the
number that gates answer quality. MRR additionally rewards putting
the right document first.
"""

from __future__ import annotations

import numpy as np


def recall_at_k(ranked_doc_ids: list[str], gold_doc_ids: tuple[str, ...], k: int) -> float:
    """Fraction of gold documents present in the top-k ranking."""
    if k < 1:
        raise ValueError("k must be >= 1")
    if not gold_doc_ids:
        raise ValueError("gold_doc_ids must not be empty")
    top_k = set(ranked_doc_ids[:k])
    hits = sum(1 for g in gold_doc_ids if g in top_k)
    return hits / len(gold_doc_ids)


def reciprocal_rank(ranked_doc_ids: list[str], gold_doc_ids: tuple[str, ...]) -> float:
    """1 / rank of the first gold document, or 0 if none is ranked."""
    gold = set(gold_doc_ids)
    for index, doc_id in enumerate(ranked_doc_ids, start=1):
        if doc_id in gold:
            return 1.0 / index
    return 0.0


def summarize_latencies(latencies_ms: list[float]) -> dict[str, float]:
    """Mean and p95 query latency in milliseconds."""
    if not latencies_ms:
        raise ValueError("latencies_ms must not be empty")
    values = np.asarray(latencies_ms, dtype=float)
    return {
        "mean_latency_ms": float(values.mean()),
        "p95_latency_ms": float(np.percentile(values, 95)),
    }
