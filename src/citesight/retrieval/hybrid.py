"""Retriever facade.

Baseline = BM25 only. The interface already returns fused, (optionally) reranked
hits, so plugging in a dense/visual retriever later requires no changes upstream
in the agent graph or eval harness.
"""

from __future__ import annotations

from citesight.indexing.stores import InMemoryBM25Index, RetrievalHit


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    """Combine several ranked id-lists into one score map (Reciprocal Rank Fusion)."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, record_id in enumerate(ranking):
            scores[record_id] = scores.get(record_id, 0.0) + 1.0 / (k + rank + 1)
    return scores


class HybridRetriever:
    def __init__(self, text_index: InMemoryBM25Index, reranker=None) -> None:
        self._text = text_index
        self._reranker = reranker  # TODO(rerank): cross-encoder / Cohere rerank

    def retrieve(self, query: str, k: int = 8) -> list[RetrievalHit]:
        hits = self._text.search(query, k=k)
        # Upgrade path: retrieve from a dense/visual index too, then
        #   fused = reciprocal_rank_fusion([bm25_ids, visual_ids])
        # and reorder `hits` by the fused score before reranking.
        if self._reranker is not None:
            hits = self._reranker.rerank(query, hits)
        return hits
