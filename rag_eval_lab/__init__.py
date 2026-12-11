"""rag-eval-lab: held-out retrieval evaluation for RAG systems.

Compares a TF-IDF baseline against latent-semantic (TF-IDF + SVD)
embeddings on a labeled question set, the same way a production RAG
system should be evaluated before it ships.
"""

__version__ = "0.1.0"
