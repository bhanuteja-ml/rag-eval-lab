"""Loading for the corpus and the held-out evaluation set.

Both datasets are plain JSONL so they are easy to inspect, diff, and
extend. The corpus is synthetic sample data written for this project;
it contains no real patient or customer information.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CORPUS_PATH = PROJECT_ROOT / "data" / "corpus" / "documents.jsonl"
DEFAULT_EVAL_PATH = PROJECT_ROOT / "data" / "eval" / "questions.jsonl"


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str


@dataclass(frozen=True)
class EvalQuestion:
    question_id: str
    question: str
    gold_doc_ids: tuple[str, ...]


def load_documents(path: Path = DEFAULT_CORPUS_PATH) -> list[Document]:
    """Load corpus documents from a JSONL file."""
    documents: list[Document] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            doc_id = row["doc_id"]
            if doc_id in seen:
                raise ValueError(f"duplicate doc_id in corpus: {doc_id}")
            seen.add(doc_id)
            documents.append(
                Document(doc_id=doc_id, title=row["title"], text=row["text"])
            )
    if not documents:
        raise ValueError(f"no documents loaded from {path}")
    return documents


def load_eval_questions(
    path: Path = DEFAULT_EVAL_PATH,
    valid_doc_ids: set[str] | None = None,
) -> list[EvalQuestion]:
    """Load held-out evaluation questions with gold document labels.

    If ``valid_doc_ids`` is given, every gold label is checked against
    the corpus so a typo in the eval set fails loudly instead of
    silently scoring zero.
    """
    questions: list[EvalQuestion] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            gold = tuple(row["gold_doc_ids"])
            if not gold:
                raise ValueError(f"question {row['question_id']} has no gold docs")
            if valid_doc_ids is not None:
                unknown = [g for g in gold if g not in valid_doc_ids]
                if unknown:
                    raise ValueError(
                        f"question {row['question_id']} references unknown "
                        f"doc_ids: {unknown}"
                    )
            questions.append(
                EvalQuestion(
                    question_id=row["question_id"],
                    question=row["question"],
                    gold_doc_ids=gold,
                )
            )
    if not questions:
        raise ValueError(f"no eval questions loaded from {path}")
    return questions
