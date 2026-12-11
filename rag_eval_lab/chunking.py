"""Sentence-based document chunking with overlap.

Retrieval works better on chunks than on whole documents: a long
document's embedding averages away the one paragraph that answers the
question. Chunking on sentence boundaries keeps each chunk coherent,
and overlapping consecutive chunks means an answer that straddles a
boundary still appears intact in at least one chunk. That overlap is
the main reason production RAG pipelines chunk with a sliding window
instead of hard splits.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .corpus import Document

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    sentence_start: int  # index of the first sentence in the source doc


def split_sentences(text: str) -> list[str]:
    """Split text into sentences on terminal punctuation."""
    parts = _SENTENCE_RE.split(text.strip())
    return [p.strip() for p in parts if p.strip()]


def chunk_document(
    document: Document,
    max_sentences: int = 3,
    overlap_sentences: int = 1,
) -> list[Chunk]:
    """Split one document into overlapping sentence-window chunks.

    Args:
        document: the source document.
        max_sentences: sentences per chunk.
        overlap_sentences: sentences shared between consecutive chunks.
            Must be smaller than ``max_sentences`` so the window always
            advances.

    Returns:
        Chunks in document order. A document shorter than the window
        produces a single chunk.
    """
    if max_sentences < 1:
        raise ValueError("max_sentences must be >= 1")
    if not 0 <= overlap_sentences < max_sentences:
        raise ValueError("overlap_sentences must be >= 0 and < max_sentences")

    sentences = split_sentences(document.text)
    if not sentences:
        return []

    step = max_sentences - overlap_sentences
    chunks: list[Chunk] = []
    for start in range(0, len(sentences), step):
        window = sentences[start : start + max_sentences]
        chunks.append(
            Chunk(
                chunk_id=f"{document.doc_id}::{len(chunks)}",
                doc_id=document.doc_id,
                text=" ".join(window),
                sentence_start=start,
            )
        )
        if start + max_sentences >= len(sentences):
            break
    return chunks


def chunk_corpus(
    documents: list[Document],
    max_sentences: int = 3,
    overlap_sentences: int = 1,
) -> list[Chunk]:
    """Chunk every document in the corpus, preserving document order."""
    chunks: list[Chunk] = []
    for document in documents:
        chunks.extend(
            chunk_document(
                document,
                max_sentences=max_sentences,
                overlap_sentences=overlap_sentences,
            )
        )
    return chunks
