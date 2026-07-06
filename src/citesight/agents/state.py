from __future__ import annotations

from typing import TypedDict

from citesight.indexing.stores import RetrievalHit


class Citation(TypedDict):
    doc_id: str
    page_no: int
    source_url: str


class GraphState(TypedDict, total=False):
    question: str
    plan: str
    k: int
    attempts: int
    hits: list[RetrievalHit]
    answer: str
    citations: list[Citation]
    verified: bool
    groundedness: float
    verify_reason: str
