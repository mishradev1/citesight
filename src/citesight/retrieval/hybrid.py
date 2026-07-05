"""Retriever facade.

Fuses a BM25 text ranking with an optional visual (ColPali) ranking via Reciprocal
Rank Fusion. With no visual retriever it degrades cleanly to plain BM25, so the agent
graph and eval harness are unchanged whether or not visual retrieval is enabled.
"""

from __future__ import annotations

from citesight.config import Settings, get_settings
from citesight.indexing.stores import InMemoryBM25Index, RetrievalHit


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    """Combine several ranked id-lists into one score map (Reciprocal Rank Fusion)."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, record_id in enumerate(ranking):
            scores[record_id] = scores.get(record_id, 0.0) + 1.0 / (k + rank + 1)
    return scores


class HybridRetriever:
    def __init__(self, text_index: InMemoryBM25Index, visual_retriever=None, reranker=None) -> None:
        self._text = text_index
        self._visual = visual_retriever
        self._reranker = reranker  # TODO(rerank): cross-encoder / Cohere rerank

    def retrieve(self, query: str, k: int = 8) -> list[RetrievalHit]:
        text_hits = self._text.search(query, k=k)
        pool: dict[str, RetrievalHit] = {h.record.record_id: h for h in text_hits}

        if self._visual is None:
            hits = text_hits
        else:
            visual_hits = self._visual.retrieve(query, k=k)
            for h in visual_hits:
                pool.setdefault(h.record.record_id, h)
            fused = reciprocal_rank_fusion(
                [[h.record.record_id for h in text_hits], [h.record.record_id for h in visual_hits]]
            )
            ordered = sorted(fused, key=lambda rid: fused[rid], reverse=True)[:k]
            hits = [RetrievalHit(record=pool[rid].record, score=fused[rid]) for rid in ordered]

        if self._reranker is not None:
            hits = self._reranker.rerank(query, hits)
        return hits


def build_hybrid_retriever(
    text_index: InMemoryBM25Index, settings: Settings | None = None, reranker=None
) -> HybridRetriever:
    """Attach the visual retriever only when CITESIGHT_ENABLE_VISUAL is set, so the
    default path never imports torch/qdrant."""
    settings = settings or get_settings()
    visual = None
    if settings.enable_visual:
        from citesight.retrieval.visual import build_visual_retriever

        visual = build_visual_retriever(settings)
    return HybridRetriever(text_index, visual_retriever=visual, reranker=reranker)
