# rag-eval-lab

A small, runnable lab for evaluating RAG retrieval before it ships. It indexes a
40-document sample corpus, runs two retrieval methods against 30 held-out
questions with gold document labels, and reports Recall@1/3/5, MRR, and query
latency for each.

The corpus is synthetic — clinical-policy-style and operations-style documents
written for this project. No real patient or customer data is involved.

## Why this exists

In production RAG work, the retrieval layer decides what the model is allowed
to know. A document that is not retrieved cannot be cited, and a wrong document
ranked first quietly poisons the answer. The only way to know whether a
retrieval change helps is to measure it against labeled questions the system
was not tuned on. That is the habit this project demonstrates: write the gold
labels first, keep a dumb baseline honest, and let the numbers argue.

## Architecture

```
documents.jsonl ──► chunking ──► indexing ──► retrieval ──► evaluation
 (40 docs)        (sentence     (TF-IDF or    (chunk hits   (Recall@k, MRR,
                   windows,      TF-IDF+SVD)   aggregated    latency vs.
                   1-sentence                   to docs)     gold labels)
                   overlap)
```

- **Chunking** (`rag_eval_lab/chunking.py`): documents are split into
  3-sentence windows with 1 sentence of overlap. Overlap matters because an
  answer that straddles a chunk boundary still appears intact in one chunk.
  40 documents produce 119 chunks.
- **Retrievers** (`rag_eval_lab/retrievers.py`):
  - `tfidf` — TF-IDF (1–2 grams, sublinear TF) with cosine similarity. The
    classic keyword baseline.
  - `lsa_svd` — TF-IDF followed by truncated SVD to 32 latent dimensions,
    then cosine similarity. Terms that co-occur across the corpus land near
    each other, so "pre-approval" can match a document that says "prior
    authorization". This is a stand-in for neural embeddings that runs
    offline with scikit-learn — no API keys, no model downloads.
  - Chunk scores are aggregated to documents by taking the best chunk score
    per document, which is how most production systems map chunk hits back
    to sources.
- **Metrics** (`rag_eval_lab/metrics.py`): Recall@1/3/5 over document
  rankings, mean reciprocal rank, and latency (each query timed over 5 runs,
  median kept, so one scheduling hiccup does not become the reported number).
- **Evaluation** (`rag_eval_lab/evaluate.py`): loads the corpus and the
  held-out questions, fits both retrievers, scores them, prints a comparison
  table, and writes `results/metrics.json`.

## How to run

```bash
pip install -r requirements.txt
python -m rag_eval_lab.evaluate            # writes results/metrics.json
python -m rag_eval_lab.evaluate --show-misses
pytest -q
```

Chunking parameters are flags: `--max-sentences` and `--overlap-sentences`.

## Results

Held-out set: 30 questions, 40 documents, 119 chunks.

| retriever | Recall@1 | Recall@3 | Recall@5 | MRR | mean latency | p95 latency |
|---|---|---|---|---|---|---|
| tfidf | 0.750 | 0.900 | 0.933 | 0.846 | 8.84 ms | 13.91 ms |
| lsa_svd | 0.650 | 0.933 | 0.933 | 0.803 | 2.68 ms | 6.66 ms |

Recall and MRR are deterministic — same numbers on every run. Latency is
measured on one machine and moves between runs (single-digit milliseconds
either way); the table shows the run that produced the committed
`results/metrics.json`.

The baseline wins at rank 1, and that is the honest headline. On a small
corpus where most questions share vocabulary with their gold document, exact
term matching is hard to beat, and the SVD projection blurs distinctions
between sibling documents. LSA edges out TF-IDF at Recall@3, and its dense
32-dimension vectors answer queries roughly three times as fast.

### What the misses say

Running with `--show-misses` is more instructive than the averages:

- **Vocabulary gaps beat both methods.** "How do we make sure people do not
  keep access they no longer need?" (gold: quarterly access reviews) and "How
  do we practice recovering from a regional outage?" (gold: disaster recovery
  drills) miss the top 5 for both retrievers. The questions share almost no
  words with their documents ("certify or revoke entitlements", "failover
  drill"). No amount of TF-IDF tuning fixes that; it needs real semantic
  embeddings or query expansion.
- **LSA rescues paraphrases into the shortlist.** For "How much will I be
  reimbursed if I see a doctor outside the network?", TF-IDF leaves the gold
  document outside the top 3; LSA puts it at rank 3. Semantic smoothing helps
  recall exactly where wording diverges.
- **LSA also blurs near neighbors.** It ranks claims timely-filing above
  claims appeals, and the formulary above vaccinations — same-theme documents
  that TF-IDF separates cleanly on exact terms. That is the precision cost of
  a 32-dimension projection on a small corpus.

In a production system this is the point where the evaluation earns its keep:
the table says "keep TF-IDF for rank-1 precision, add embeddings for recall,
and consider a hybrid or a reranker" — a decision backed by labeled data
instead of vibes.

## Limitations

- The corpus is small and synthetic. Thirty questions give directional
  signal, not tight confidence intervals; a production eval set would have
  hundreds of questions sampled from real query logs.
- SVD embeddings are a teaching stand-in. They capture co-occurrence, not
  meaning the way a trained embedding model does, and they need the whole
  corpus refit when documents change.
- There is no answer generation here. Retrieval quality is measured on its
  own because it gates everything downstream; a generator would need its
  own groundedness evaluation on top.
- Latency is measured in-process on one machine with a 119-chunk index. It
  compares the two methods fairly, but it is not a production latency claim.

## What a production version would add

- Neural embeddings (e.g., a hosted embedding model) indexed in a vector
  database, with the same held-out harness deciding whether they beat the
  TF-IDF baseline before rollout.
- Hybrid retrieval (sparse + dense) with reciprocal rank fusion, plus a
  cross-encoder reranker over the top 20 candidates — the misses above are
  exactly the cases reranking fixes.
- An eval set grown from real user questions, refreshed as documents change,
  with per-question regression tracking in CI so a corpus or model change
  that drops Recall@5 fails the build.
- Answer-level checks: citation coverage and groundedness scoring against
  the retrieved chunks, monitored in production with drift alerts.

## Project layout

```
data/corpus/documents.jsonl   40 synthetic documents
data/eval/questions.jsonl     30 held-out questions with gold doc labels
rag_eval_lab/corpus.py        dataset loading and label validation
rag_eval_lab/chunking.py      sentence-window chunking with overlap
rag_eval_lab/retrievers.py    TF-IDF and LSA retrievers
rag_eval_lab/metrics.py       Recall@k, MRR, latency summaries
rag_eval_lab/evaluate.py      CLI: run the evaluation, write results
tests/                        chunking, retriever, and metric tests
results/metrics.json          generated by the evaluation run
```

Tests run in CI on Python 3.11 and 3.12 (`.github/workflows/ci.yml`), and CI
also executes the evaluation as a smoke check.
