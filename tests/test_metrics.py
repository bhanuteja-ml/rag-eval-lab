import pytest

from rag_eval_lab.metrics import recall_at_k, reciprocal_rank, summarize_latencies

RANKED = ["doc-a", "doc-b", "doc-c", "doc-d"]


def test_recall_at_k_single_gold():
    assert recall_at_k(RANKED, ("doc-b",), k=1) == 0.0
    assert recall_at_k(RANKED, ("doc-b",), k=3) == 1.0


def test_recall_at_k_multiple_gold():
    # One of two gold docs in top 2 -> 0.5; both in top 4 -> 1.0
    assert recall_at_k(RANKED, ("doc-a", "doc-d"), k=2) == 0.5
    assert recall_at_k(RANKED, ("doc-a", "doc-d"), k=4) == 1.0


def test_recall_at_k_rejects_bad_inputs():
    with pytest.raises(ValueError):
        recall_at_k(RANKED, ("doc-a",), k=0)
    with pytest.raises(ValueError):
        recall_at_k(RANKED, (), k=1)


def test_reciprocal_rank():
    assert reciprocal_rank(RANKED, ("doc-a",)) == 1.0
    assert reciprocal_rank(RANKED, ("doc-c",)) == pytest.approx(1 / 3)
    assert reciprocal_rank(RANKED, ("doc-missing",)) == 0.0


def test_summarize_latencies():
    summary = summarize_latencies([10.0, 20.0, 30.0, 40.0])
    assert summary["mean_latency_ms"] == 25.0
    assert summary["p95_latency_ms"] == pytest.approx(38.5)
    with pytest.raises(ValueError):
        summarize_latencies([])
