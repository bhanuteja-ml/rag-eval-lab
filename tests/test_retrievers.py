import pytest

from rag_eval_lab.chunking import chunk_corpus
from rag_eval_lab.corpus import Document
from rag_eval_lab.retrievers import LsaRetriever, TfidfRetriever

FIXTURE_DOCS = [
    Document(
        doc_id="cats",
        title="Cats",
        text=(
            "Cats are small domesticated mammals known for their independence. "
            "A cat sleeps for much of the day and grooms itself frequently. "
            "Many households keep cats as pets for companionship."
        ),
    ),
    Document(
        doc_id="dogs",
        title="Dogs",
        text=(
            "Dogs are loyal domesticated animals often called man's best friend. "
            "A dog needs daily walks and regular training. "
            "Working dogs assist with herding, guarding, and search and rescue."
        ),
    ),
    Document(
        doc_id="quantum",
        title="Quantum Computing",
        text=(
            "Quantum computers use qubits that can exist in superposition. "
            "Entanglement allows qubits to be correlated in ways classical bits cannot. "
            "Quantum algorithms promise speedups for factoring and simulation."
        ),
    ),
    Document(
        doc_id="gardening",
        title="Gardening",
        text=(
            "Tomatoes need full sun and consistent watering to thrive. "
            "Healthy soil with compost improves vegetable yields. "
            "Gardeners should rotate crops each season to prevent disease."
        ),
    ),
]


@pytest.fixture(scope="module")
def chunks():
    return chunk_corpus(FIXTURE_DOCS, max_sentences=2, overlap_sentences=1)


@pytest.mark.parametrize("retriever_cls", [TfidfRetriever, LsaRetriever])
def test_known_query_returns_expected_doc_first(retriever_cls, chunks):
    retriever = retriever_cls(chunks).fit()
    outcome = retriever.search("How do qubits and entanglement work?")
    assert outcome.results[0].doc_id == "quantum"
    assert outcome.latency_ms >= 0


@pytest.mark.parametrize("retriever_cls", [TfidfRetriever, LsaRetriever])
def test_search_ranks_all_documents(retriever_cls, chunks):
    retriever = retriever_cls(chunks).fit()
    outcome = retriever.search("pets at home", top_k_docs=10)
    ranked_ids = [r.doc_id for r in outcome.results]
    assert set(ranked_ids) == {"cats", "dogs", "quantum", "gardening"}
    scores = [r.score for r in outcome.results]
    assert scores == sorted(scores, reverse=True)


def test_search_before_fit_raises(chunks):
    with pytest.raises(RuntimeError):
        TfidfRetriever(chunks).search("anything")
