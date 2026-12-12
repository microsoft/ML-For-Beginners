"""Lexical test double for retrieval with source attribution.

Note: This module implements a deterministic lexical overlap test double
over a fixed three-document local fixture. It is NOT a production vector
search engine, embedding model, or SVR forecasting pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass

FIXTURE_DOCUMENTS: dict[str, str] = {
    "A": "red apple",
    "B": "green apple",
    "C": "blue sky",
}


@dataclass(frozen=True)
class RetrievalHit:
    """Single retrieved document attribution record."""

    doc_id: str
    overlap_score: int
    text: str


def tokenize(text: str) -> set[str]:
    """Normalize text to a set of lowercase whitespace-delimited tokens."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    return set(text.lower().split())


def retrieve_documents(
    query: str,
    documents: dict[str, str] | None = None,
) -> list[RetrievalHit]:
    """Rank local documents by lowercase word-set overlap with deterministic tie-breaking.

    Boundary rule:
    - Documents with zero token overlap (overlap_score == 0) are excluded so
      unmatched queries (e.g. "ocean") return an empty list [].
    - Ties in overlap_score are broken deterministically by ascending doc_id.
    """
    if not isinstance(query, str):
        raise TypeError("query must be a string")

    corpus = FIXTURE_DOCUMENTS if documents is None else documents
    query_tokens = tokenize(query)
    if not query_tokens:
        return []

    hits: list[RetrievalHit] = []
    for doc_id, text in corpus.items():
        doc_tokens = tokenize(text)
        overlap = len(query_tokens & doc_tokens)
        if overlap > 0:
            hits.append(RetrievalHit(doc_id=doc_id, overlap_score=overlap, text=text))

    hits.sort(key=lambda item: (-item.overlap_score, item.doc_id))
    return hits


def retrieve_doc_ids(
    query: str,
    documents: dict[str, str] | None = None,
) -> list[str]:
    """Return ranked document IDs with source attribution for a query."""
    return [hit.doc_id for hit in retrieve_documents(query, documents=documents)]


if __name__ == "__main__":
    for sample_query in ("red apple", "apple", "ocean"):
        results = retrieve_documents(sample_query)
        print(f"query={sample_query!r} -> doc_ids={[r.doc_id for r in results]} hits={results}")
