"""Two retrievers to compare: TF-IDF baseline vs. latent-semantic embeddings.

Both retrievers index chunks and answer queries with cosine
similarity. Document scores are the best (max) chunk score per
document, which is how most production systems aggregate chunk hits
back to source documents.

The embedding retriever uses TF-IDF followed by truncated SVD
(latent semantic analysis). It is not a neural embedding model, but
it captures the property that matters for this comparison: terms that
co-occur across the corpus end up near each other, so a query using
"pre-approval" can still match a document that says "prior
authorization". Everything runs offline with scikit-learn — no API
keys, no model downloads.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .chunking import Chunk


@dataclass(frozen=True)
class SearchResult:
    doc_id: str
    score: float
    best_chunk_id: str
    best_chunk_text: str


@dataclass(frozen=True)
class QueryOutcome:
    results: list[SearchResult]  # documents ranked by best chunk score
    latency_ms: float


class _BaseRetriever:
    """Shared indexing/search plumbing; subclasses build the vectors."""

    name: str = "base"

    def __init__(self, chunks: list[Chunk]) -> None:
        if not chunks:
            raise ValueError("cannot build a retriever over zero chunks")
        self._chunks = chunks
        self._matrix: np.ndarray | None = None

    # -- implemented by subclasses -------------------------------------
    def _embed_documents(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError

    def _embed_query(self, query: str) -> np.ndarray:
        raise NotImplementedError

    # -- public API -----------------------------------------------------
    def fit(self) -> "_BaseRetriever":
        texts = [c.text for c in self._chunks]
        self._matrix = normalize(self._embed_documents(texts))
        return self

    def search(self, query: str, top_k_docs: int = 10) -> QueryOutcome:
        """Return documents ranked by their best-matching chunk."""
        if self._matrix is None:
            raise RuntimeError("call fit() before search()")
        start = time.perf_counter()
        query_vec = normalize(self._embed_query(query))
        scores = (self._matrix @ query_vec.T).ravel()
        latency_ms = (time.perf_counter() - start) * 1000.0

        best_by_doc: dict[str, SearchResult] = {}
        for chunk, score in zip(self._chunks, scores):
            current = best_by_doc.get(chunk.doc_id)
            if current is None or score > current.score:
                best_by_doc[chunk.doc_id] = SearchResult(
                    doc_id=chunk.doc_id,
                    score=float(score),
                    best_chunk_id=chunk.chunk_id,
                    best_chunk_text=chunk.text,
                )
        ranked = sorted(
            best_by_doc.values(), key=lambda r: r.score, reverse=True
        )
        return QueryOutcome(results=ranked[:top_k_docs], latency_ms=latency_ms)


class TfidfRetriever(_BaseRetriever):
    """Sparse TF-IDF cosine retrieval — the classic keyword baseline."""

    name = "tfidf"

    def __init__(self, chunks: list[Chunk]) -> None:
        super().__init__(chunks)
        self._vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=1,
        )

    def _embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._vectorizer.fit_transform(texts).toarray()

    def _embed_query(self, query: str) -> np.ndarray:
        return self._vectorizer.transform([query]).toarray()


class LsaRetriever(_BaseRetriever):
    """TF-IDF + truncated SVD latent-semantic embeddings.

    ``n_components`` is capped by the corpus size: SVD cannot produce
    more components than there are chunks or vocabulary terms.
    """

    name = "lsa_svd"

    def __init__(self, chunks: list[Chunk], n_components: int = 32) -> None:
        super().__init__(chunks)
        self._requested_components = n_components
        self._vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=1,
        )
        self._svd: TruncatedSVD | None = None

    def _embed_documents(self, texts: list[str]) -> np.ndarray:
        tfidf = self._vectorizer.fit_transform(texts)
        max_components = min(tfidf.shape) - 1
        n_components = max(2, min(self._requested_components, max_components))
        self._svd = TruncatedSVD(n_components=n_components, random_state=42)
        return self._svd.fit_transform(tfidf)

    def _embed_query(self, query: str) -> np.ndarray:
        if self._svd is None:
            raise RuntimeError("call fit() before search()")
        return self._svd.transform(self._vectorizer.transform([query]))
