import pytest

from rag_eval_lab.chunking import chunk_document, split_sentences
from rag_eval_lab.corpus import Document


def make_doc(text: str) -> Document:
    return Document(doc_id="doc-1", title="Test", text=text)


def test_split_sentences_basic():
    text = "First sentence. Second sentence! Third one? Trailing fragment"
    assert split_sentences(text) == [
        "First sentence.",
        "Second sentence!",
        "Third one?",
        "Trailing fragment",
    ]


def test_chunking_overlap_shares_sentences():
    doc = make_doc("S1. S2. S3. S4. S5.")
    chunks = chunk_document(doc, max_sentences=3, overlap_sentences=1)
    assert [c.text for c in chunks] == ["S1. S2. S3.", "S3. S4. S5."]
    assert [c.sentence_start for c in chunks] == [0, 2]


def test_chunking_covers_every_sentence():
    doc = make_doc(" ".join(f"Sentence {i}." for i in range(10)))
    chunks = chunk_document(doc, max_sentences=3, overlap_sentences=1)
    covered = set()
    for chunk in chunks:
        covered.update(split_sentences(chunk.text))
    assert covered == {f"Sentence {i}." for i in range(10)}


def test_short_document_single_chunk():
    doc = make_doc("Only one sentence here.")
    chunks = chunk_document(doc, max_sentences=3, overlap_sentences=1)
    assert len(chunks) == 1
    assert chunks[0].text == "Only one sentence here."
    assert chunks[0].chunk_id == "doc-1::0"


def test_chunking_rejects_bad_overlap():
    doc = make_doc("S1. S2.")
    with pytest.raises(ValueError):
        chunk_document(doc, max_sentences=2, overlap_sentences=2)
    with pytest.raises(ValueError):
        chunk_document(doc, max_sentences=0, overlap_sentences=0)
